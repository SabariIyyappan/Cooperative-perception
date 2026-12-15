# -*- coding: utf-8 -*-
"""
RQ1 metrics (DECISIONS §5), on top of idc_v3/metrics_v3.py. Same dumps, labels, bootstrap and output format.

Added to the v3 metric set:
- Heading-aware matching criteria, each giving the full v3 family (ap_, idcap_, rec_idc_, rec_C1_ ...):
  - `cdh2.0`: centre within 2 m and folded heading error (0-90 deg) <= 30 deg. Primary.
  - `cdhs2.0`: centre within 2 m and signed heading error (0-180 deg) <= 30 deg. Also fails boxes that point backwards.
- Lead time under `cd2.0`, `cdh2.0`, `cdhs2.0` (`lead_<crit>_med_s`, `_share`, `_n`).
- IDC heading error of boxes detected under `cd2.0`: `herr_{fold,sign}_{idc,all}_{med,p90,gt30}`.
- False positives per frame: `fp_frame` (all unmatched predictions) and `fp_path` (only those inside the ego's
  4 s path corridor).

Usage (from CoAlign/, env coalign):
  python opencood/tools/idc_v4/metrics_ext.py --labels ../results/idc_v3/P3/labels_v3_suite.pkl \
      --dumps ../results/idc_v3/P3/dumps --models fusion_noBA ego_only heal_fcooper_fusion ... \
      --out_dir ../results/idc_v4/metrics/v3_pilot
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np

from opencood.tools.idc_v3 import metrics_v3 as mv3
from opencood.tools.idc_v3.label_v3 import load_cfg
from opencood.utils.transformation_utils import x_to_world

HEAD_TOL = 30.0
CORRIDOR_HALF_M = 2.0
CORRIDOR_S = 4.0
CORRIDOR_FRONT_M = 5.0
HEAD_CRITS = ('cdh2.0', 'cdhs2.0')


# ---------------------------------------------------------------------------------------------- geometry
def front_yaw(corners):
    """(N, 8, 3) boxes in OpenCOOD corner order (0, 1 front; 2, 3 rear) -> front direction, degrees."""
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 8, 3)[:, :4, :2]
    v = c[:, :2].mean(1) - c[:, 2:4].mean(1)
    return np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def fold90(d):
    d = np.abs(np.asarray(d, dtype=np.float64)) % 180.0
    return np.minimum(d, 180.0 - d)


def fold180(d):
    d = np.abs(np.asarray(d, dtype=np.float64)) % 360.0
    return np.minimum(d, 360.0 - d)


def match_centre_heading(pred_corners, pred_score, gt_corners, gt_ids, radius, tol=HEAD_TOL, signed=False):
    """Greedy by descending score: nearest unmatched GT with centre <= radius and heading error <= tol.
    -> (scores sorted desc, matched gt id or -1), like metrics_v3.match_centre."""
    s = np.asarray(pred_score, dtype=np.float64).reshape(-1)
    order = np.argsort(-s)
    out = np.full(len(s), -1, dtype=np.int64)
    if len(s) and len(gt_ids):
        pc, gc = mv3.centres(pred_corners)[order], mv3.centres(gt_corners)
        py, gy = front_yaw(pred_corners)[order], front_yaw(gt_corners)
        fold = fold180 if signed else fold90
        free = np.ones(len(gt_ids), dtype=bool)
        for i in range(len(order)):
            d = np.linalg.norm(gc - pc[i], axis=1)
            d[~free | (fold(py[i] - gy) > tol)] = np.inf
            k = int(np.argmin(d))
            if d[k] <= radius:
                out[i] = int(gt_ids[k])
                free[k] = False
    return s[order], out


def _head_crit(signed):
    return lambda fr, radius: match_centre_heading(fr['pred_corners'], fr['pred_score'], fr['gt_corners'],
                                                   fr['gt_ids'], radius, HEAD_TOL, signed)


mv3.EXTRA_CRITS.update({'cdh2.0': _head_crit(False), 'cdhs2.0': _head_crit(True)})


def seg_dist(p, a, b):
    """Distance of points p (N, 2) to segment a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def in_corridor(xy, path):
    """xy (N, 2) and path (M, 2), both in the current ego frame -> bool (N,)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    d = seg_dist(xy, np.zeros(2), np.array([CORRIDOR_FRONT_M, 0.0]))
    for a, b in zip(path[:-1], path[1:]):
        d = np.minimum(d, seg_dist(xy, a, b))
    return d <= CORRIDOR_HALF_M


def ego_paths(run, labels):
    """(scene, ts) -> ego positions over the next CORRIDOR_S seconds, in that frame's ego (LiDAR) frame."""
    by_scene = defaultdict(list)
    for fr in run['frames']:
        by_scene[fr['key'][0]].append(fr)
    out = {}
    for scene, frs in by_scene.items():
        frs.sort(key=lambda f: int(f['key'][1]))
        tsi = np.array([int(f['key'][1]) for f in frs], dtype=np.float64)
        lab = [(i, labels['frames'][tuple(f['key'])]['time']) for i, f in enumerate(frs)
               if tuple(f['key']) in labels['frames']]
        if len(lab) < 2:
            continue
        (i0, t0), (i1, t1) = lab[0], lab[-1]
        dt = (t1 - t0) / max(tsi[i1] - tsi[i0], 1e-9)
        times = t0 + (tsi - tsi[i0]) * dt
        world = np.array([x_to_world(f['lidar_pose'][0])[:3, 3] for f in frs])
        for k, f in enumerate(frs):
            inv = np.linalg.inv(x_to_world(f['lidar_pose'][0]))
            fut = (times >= times[k] - 1e-6) & (times <= times[k] + CORRIDOR_S + 1e-6)
            p = (world[fut] @ inv[:3, :3].T + inv[:3, 3])[:, :2]
            out[tuple(f['key'])] = p
    return out


# ---------------------------------------------------------------------------------------------- per-scene extras
def scene_extras(run, labels, thr, radius):
    """-> {scene: {'fp_frame': (n, frames), 'fp_path': (n, frames)}}, {scene: {vals name: [values]}}."""
    paths = ego_paths(run, labels)
    rec = defaultdict(lambda: {'fp_frame': [0, 0], 'fp_path': [0, 0]})
    vals = defaultdict(lambda: defaultdict(list))
    for fr in run['frames']:
        key = tuple(fr['key'])
        lab = labels['frames'].get(key)
        if lab is None:
            continue
        scene = key[0]
        score = np.asarray(fr['pred_score'], dtype=np.float64).reshape(-1)
        order = np.argsort(-score)
        s, gid = mv3.match_centre(fr['pred_corners'], fr['pred_score'], fr['gt_corners'], fr['gt_ids'], radius)
        pc = np.asarray(fr['pred_corners']).reshape(-1, 8, 3)[order]
        fp = (gid < 0) & (s >= thr)
        r = rec[scene]
        r['fp_frame'][0] += int(fp.sum())
        r['fp_frame'][1] += 1
        if key in paths:
            r['fp_path'][0] += int(in_corridor(mv3.centres(pc[fp]), paths[key]).sum()) if fp.any() else 0
            r['fp_path'][1] += 1
        lo = {o['id']: o for o in lab['objects']}
        gyaw = dict(zip([int(g) for g in fr['gt_ids']], front_yaw(fr['gt_corners'])))
        pyaw = front_yaw(pc) if len(pc) else np.zeros(0)
        for i in np.where((gid >= 0) & (s >= thr))[0]:
            o = lo.get(int(gid[i]))
            if o is None or o['is_cav']:
                continue
            e = pyaw[i] - gyaw[int(gid[i])]
            groups = ('all', 'idc') if o['idc'] else ('all',)
            for g in groups:
                vals[scene][f'herr_fold_{g}'].append(float(fold90(e)))
                vals[scene][f'herr_sign_{g}'].append(float(fold180(e)))
    return {k: {m: tuple(v) for m, v in d.items()} for k, d in rec.items()}, vals


# ---------------------------------------------------------------------------------------------- value statistics
def wquantile(x, w, q):
    o = np.argsort(x)
    x, cw = x[o], np.cumsum(w[o])
    return float(x[np.searchsorted(cw, q * cw[-1])])


def val_stats(x, w=None):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0 or (w is not None and w.sum() == 0):
        return {'med': math.nan, 'p90': math.nan, 'gt30': math.nan}
    w = np.ones(len(x)) if w is None else w
    return {'med': wquantile(x, w, 0.5), 'p90': wquantile(x, w, 0.9), 'gt30': float(w @ (x > 30.0) / w.sum())}


def vals_point_and_boot(vals, scenes, reps, seed):
    """Point estimates and scene-bootstrap samples (same resamples as metrics_v3.bootstrap) for value metrics."""
    names = sorted({m for s in scenes for m in vals.get(s, {})})
    point, boot = {}, defaultdict(list)
    cat = {}
    for m in names:
        xs = [np.asarray(vals.get(s, {}).get(m, []), dtype=np.float64) for s in scenes]
        x = np.concatenate(xs) if xs else np.zeros(0)
        idx = np.concatenate([np.full(len(v), i) for i, v in enumerate(xs)]).astype(np.int64)
        cat[m] = (x, idx)
        for k, v in val_stats(x).items():
            point[f'{m}_{k}'] = v
    rng = np.random.default_rng(seed)
    n = len(scenes)
    for _ in range(reps if n else 0):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        for m, (x, idx) in cat.items():
            for k, v in val_stats(x, cnt[idx]).items():
                boot[f'{m}_{k}'].append(v)
    return point, boot


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--dumps', nargs='+', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--group_by', nargs='*', default=[])
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--reps', type=int, default=None)
    args = ap.parse_args()
    import pickle
    cfg = load_cfg()
    reps = args.reps if args.reps is not None else cfg['bootstrap_reps']
    seed, thr, radius = cfg['bootstrap_seed'], cfg['score_thresh'], cfg['centre_dist_m']
    cd = f'cd{radius}'
    crits = list(mv3.IOU_CRITS) + [cd] + list(HEAD_CRITS)
    with open(args.labels, 'rb') as f:
        labels = pickle.load(f)
    runs = mv3.load_runs(args.dumps)
    if args.models:
        runs = {k: v for k, v in runs.items() if k in args.models}
    per_by_model, vals_by_model, scene_sets = {}, {}, None
    for name, run in runs.items():
        tables, _ = mv3.build_tables(run, labels, crits, radius)
        per = mv3.compute(tables, labels, sorted(tables), cfg, crits)
        rec, vals = scene_extras(run, labels, thr, radius)
        for s in per:
            for c in (cd,) + HEAD_CRITS:
                per[s][f'lead_{c}'] = ('early', mv3.scene_events(tables[s], labels['frames'], s, c, thr,
                                                                 cfg['earliness_persist_frames']))
            for m in ('fp_frame', 'fp_path'):
                per[s][m] = ('rec', rec.get(s, {}).get(m, (0, 0)))
        per_by_model[name], vals_by_model[name] = per, vals
        scene_sets = set(per) if scene_sets is None else scene_sets & set(per)
        print(f'{name}: {len(per)} scenes', flush=True)
    scenes_all = sorted(scene_sets or [])
    if not scenes_all:
        raise SystemExit('no scene has both labels and dump frames')
    groups = {'all': scenes_all}
    info = labels['meta'].get('scenes', {})
    for key in args.group_by:
        for s in scenes_all:
            val = '+'.join(f'{p}={info.get(s, {}).get(p)}' for p in key.split('+'))
            groups.setdefault(val, []).append(s)
    rows = []
    for gname, scenes in groups.items():
        point = {m: mv3.aggregate(p, scenes, cfg['earliness_early_s']) for m, p in per_by_model.items()}
        boot = mv3.bootstrap(per_by_model, scenes, reps, seed, cfg['earliness_early_s'])
        for m in per_by_model:
            vp, vb = vals_point_and_boot(vals_by_model[m], scenes, reps, seed)
            for k, v in list(point[m].items()) + list(vp.items()):
                lo, hi = mv3.ci((boot[m] if k in point[m] else vb)[k]) if reps else (math.nan, math.nan)
                rows.append({'group': gname, 'model': m, 'metric': k, 'value': v, 'lo': lo, 'hi': hi,
                             'n_scenes': len(scenes)})
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'metrics_ext.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(runs)} models, {len(scenes_all)} scenes -> {args.out_dir}/metrics_ext.csv')


if __name__ == '__main__':
    main()
