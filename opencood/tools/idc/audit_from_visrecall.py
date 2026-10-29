# -*- coding: utf-8 -*-
"""
IDC stage 7 (Phase 2, no new inference): join Level A labels with the S0 (visrecall)
per-frame dumps.

E6  per mode and pose-noise level, at IoU 0.5 / 0.7: AP and recall (score >=
    score_thresh) of all GT, ego_visible, sole_source, multi_source, IDC,
    redundant-critical and sole_source-non-critical objects, on the labelled
    frames, with 95 % scenario-bootstrap CIs. Slopes (sigma 0 -> 0.8) of AP70,
    all-object recall and IDC-Recall, and the bootstrap CI of the slope ratios.
E7  detection-driven planning: the scene is rebuilt from the model's detections
    (matched at IoU 0.5 -> GT id and GT velocity; unmatched -> static obstacle;
    peer CAV states known in fusion modes), planned with planner_pdm and
    evaluated on ground truth. Reports GT at-fault collision rate per mode/noise,
    overall and on frames that contain an IDC instance.

IDC instances whose object is absent from a dump's gt_ids (outside gt_range)
are dropped and counted.

Usage:
  python opencood/tools/idc/audit_from_visrecall.py --labels ../results/idc/phase1/labels_test.pkl \
      --visrecall_dir ../results/visrecall --data_dir dataset/OPV2V/test --out_dir ../results/idc/phase2
"""

import argparse
import csv
import os
import pickle
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from opencood.tools.idc.planner_pdm import Planner, gt_observation
from opencood.tools.idc.scene_builder import ScenarioData
from opencood.tools.visrecall.analyze_visrecall import bootstrap, load_runs
from opencood.utils.box_utils import corner_to_center
from opencood.utils.eval_utils import calculate_ap
from opencood.utils.transformation_utils import x_to_world

CLASSES = ('all', 'ego_visible', 'sole_source', 'multi_source', 'idc', 'redundant_critical',
           'sole_noncritical', 'unavailable')


def object_tags(r):
    tags = ['all', r['cls']]
    if r['idc']:
        tags.append('idc')
    if r['redundant_critical']:
        tags.append('redundant_critical')
    if r['cls'] == 'sole_source' and not r['safety_critical'] and not r['is_cav']:
        tags.append('sole_noncritical')
    return tags


def frame_hits(fr, iou, score_thresh):
    m = fr['matches'][iou]
    ok = (m['tp'] == 1) & (m['score'] >= score_thresh)
    return set(m['gt_id'][ok].tolist())


def e6_tables(labels, runs, ious, score_thresh, exclude_cav):
    """Returns per (mode, std, iou): counts {scen: {cls: [n, hit]}}, ap stats per scen, dropped."""
    out = {}
    for (mode, std), run in sorted(runs.items()):
        for iou in ious:
            cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))
            stats = defaultdict(lambda: {'score': [], 'tp': [], 'gt': 0})
            dropped = defaultdict(int)
            for fr in run['frames']:
                key = tuple(fr['key'])
                if key not in labels:
                    continue
                scen = key[0]
                m = fr['matches'][iou]
                stats[scen]['score'] += m['score'].tolist()
                stats[scen]['tp'] += m['tp'].tolist()
                stats[scen]['gt'] += len(fr['gt_ids'])
                hits = frame_hits(fr, iou, score_thresh)
                gt_ids = set(fr['gt_ids'].tolist())
                for r in labels[key]['objects']:
                    if exclude_cav and r['is_cav']:
                        continue
                    tags = object_tags(r)
                    if r['id'] not in gt_ids:
                        for t in tags:
                            dropped[t] += 1
                        continue
                    for t in tags:
                        cnt[scen][t][0] += 1
                        cnt[scen][t][1] += int(r['id'] in hits)
            out[(mode, std, iou)] = (cnt, stats, dropped)
    return out


def recall(cnt, scens, cls):
    n = sum(cnt[s][cls][0] for s in scens)
    h = sum(cnt[s][cls][1] for s in scens)
    return h / n if n else float('nan'), n


def ap_of(stats, scens, iou):
    rs = {iou: {'score': [], 'tp': [], 'fp': [], 'gt': 0}}
    for s in scens:
        rs[iou]['score'] += stats[s]['score']
        rs[iou]['tp'] += stats[s]['tp']
        rs[iou]['fp'] += [1 - t for t in stats[s]['tp']]
        rs[iou]['gt'] += stats[s]['gt']
    if rs[iou]['gt'] == 0 or not rs[iou]['tp']:
        return float('nan')
    return calculate_ap(rs, iou)[0]


# ------------------------------------------------------------------ E7
def det_scene(scene, fr, iou, score_thresh, bsm):
    """Replace the scene's objects with detections of one S0 (visrecall) frame (world BEV)."""
    T = x_to_world(fr['lidar_pose_clean'][0])
    keep = fr['pred_score'] >= score_thresh if len(fr['pred_score']) else np.zeros(0, dtype=bool)
    corners = fr['pred_corners'][keep] if len(fr['pred_score']) else np.zeros((0, 8, 3))
    score = fr['pred_score'][keep] if len(fr['pred_score']) else np.zeros(0)
    # gt_id per prediction (matches are in descending-score order)
    m = fr['matches'][iou]
    order = np.argsort(-fr['pred_score']) if len(fr['pred_score']) else np.zeros(0, dtype=int)
    gid_by_pred = np.full(len(fr['pred_score']), -1, dtype=np.int64)
    gid_by_pred[order] = m['gt_id']
    gid = gid_by_pred[keep] if len(fr['pred_score']) else np.zeros(0, dtype=np.int64)
    ob = scene['objects']
    row = {int(o): j for j, o in enumerate(ob['ids'])}
    ego_id, eb = int(scene['ego']['id']), scene['ego']['box']
    boxes, vels, ids = [], [], []
    if len(corners):
        cw = np.c_[corners.reshape(-1, 3), np.ones(len(corners) * 8)] @ T.T
        c7 = corner_to_center(cw[:, :3].reshape(-1, 8, 3), order='lwh')
        for k in range(len(c7)):
            b = np.array([c7[k, 0], c7[k, 1], c7[k, 6], c7[k, 3] / 2, c7[k, 4] / 2])
            g = int(gid[k])
            # the ego's own body is in the library GT (peers list it) and fusion detects it: never an obstacle
            if g == ego_id or (g < 0 and np.hypot(b[0] - eb[0], b[1] - eb[1]) < eb[3]):
                continue
            if g >= 0 and g in row:
                vels.append(ob['vel0'][row[g]])
                ids.append(g)
            else:
                vels.append(np.zeros(2))
                ids.append(-1 - k)                    # false positive or unknown: static obstacle
            boxes.append(b)
    # peer CAV states over V2X
    if bsm:
        for c in fr['cav_id_list'][1:]:
            c = int(c)
            if c in row and c not in ids:
                j = row[c]
                boxes.append(ob['box0'][j])
                vels.append(ob['vel0'][j])
                ids.append(c)
    n = len(ids)
    sc = dict(scene)
    sc['objects'] = {'ids': np.array(ids, dtype=np.int64),
                     'is_cav': np.zeros(n, dtype=bool),
                     'box0': np.array(boxes).reshape(n, 5),
                     'vel0': np.array(vels).reshape(n, 2),
                     'vel_src': np.array(['det'] * n), 'row': np.arange(n)}
    return sc


def e7_scenario(job):
    scen_dir, cfg, frames_by_run, idc_keys, iou, score_thresh = job
    sd = ScenarioData(scen_dir, cfg)
    planner = Planner(cfg)
    H = int(round(cfg['horizon_s'] / cfg['dt']))
    cap = int(round(cfg['ttc_cap_s'] / cfg['dt']))
    K = max(H + cap, planner.n + max(cfg['planner_ttc_steps']))
    ti_of = {ts: i for i, ts in enumerate(sd.timestamps)}
    out = []
    scenes = {}
    for (mode, std), frs in frames_by_run.items():
        for fr in frs:
            ts = fr['key'][1]
            if ts not in scenes:
                scenes[ts] = sd.build_frame(ti_of[ts], K=K)
            scene = scenes[ts]
            sc = det_scene(scene, fr, iou, score_thresh, bsm=mode != 'ego_only')
            prep = planner.prepare(sc)
            pl = planner.plan(prep, np.ones(len(sc['objects']['ids']), dtype=bool))
            ev = planner.evaluate_gt(prep, pl, gt_observation(scene), H)
            idc_ids = idc_keys.get((sd.name, ts), set())
            unsafe_idc = any(o in ev['at_fault_ids'] or ev['min_ttc'].get(o, np.inf) < cfg['ttc_threshold_s']
                             for o in idc_ids)
            out.append({'mode': mode, 'std': std, 'scenario': sd.name, 'timestamp': ts,
                        'at_fault': ev['at_fault'], 'cost': ev['cost'], 'decision': pl['decision'],
                        'has_idc': bool(idc_ids), 'unsafe_wrt_idc': bool(unsafe_idc)})
    print(f'E7 {sd.name}: {len(out)} plans', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--visrecall_dir', required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ious', type=float, nargs='+', default=[0.5, 0.7])
    ap.add_argument('--n_boot', type=int, default=None)
    ap.add_argument('--exclude_cav', action='store_true',
                    help='drop CAV bodies from all classes (default on when the labels set exclude_agent_bodies)')
    ap.add_argument('--skip_e7', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    with open(args.labels, 'rb') as f:
        L = pickle.load(f)
    cfg, labels = L['meta']['cfg'], L['frames']
    args.exclude_cav = args.exclude_cav or cfg.get('exclude_agent_bodies', False)
    n_boot = args.n_boot or cfg['bootstrap_reps']
    score_thresh = cfg['score_thresh']
    runs = load_runs(args.visrecall_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    tag = '_nocav' if args.exclude_cav and not cfg.get('exclude_agent_bodies', False) else ''

    # ---------------- E6
    tabs = e6_tables(labels, runs, args.ious, score_thresh, args.exclude_cav)
    rows = []
    for (mode, std, iou), (cnt, stats, dropped) in sorted(tabs.items()):
        scens = sorted(stats.keys())
        a = ap_of(stats, scens, iou)
        lo, hi = bootstrap(lambda s: ap_of(stats, s, iou), scens, min(n_boot, 500), rng)
        rows.append([mode, std, iou, 'AP', '', a, lo, hi, 0])
        for c in CLASSES:
            r, n = recall(cnt, scens, c)
            lo, hi = bootstrap(lambda s, c=c: recall(cnt, s, c)[0], scens, n_boot, rng)
            rows.append([mode, std, iou, 'recall', c, r, lo, hi, n])
            rows.append([mode, std, iou, 'dropped', c, dropped.get(c, 0), '', '', ''])
    with open(os.path.join(args.out_dir, f'e6_recall{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mode', 'noise', 'iou', 'metric', 'cls', 'value', 'ci_lo', 'ci_hi', 'n'])
        w.writerows(rows)

    # slopes and ratios with paired scenario bootstrap
    srows = []
    for mode in ('fusion_BA', 'fusion_noBA'):
        for iou in args.ious:
            if (mode, 0.0, iou) not in tabs or (mode, 0.8, iou) not in tabs:
                continue
            c0, s0, _ = tabs[(mode, 0.0, iou)]
            c8, s8, _ = tabs[(mode, 0.8, iou)]
            scens = sorted(s0.keys())

            def slopes(sc):
                ap_s = (ap_of(s0, sc, iou) - ap_of(s8, sc, iou)) / 0.8
                all_s = (recall(c0, sc, 'all')[0] - recall(c8, sc, 'all')[0]) / 0.8
                idc_s = (recall(c0, sc, 'idc')[0] - recall(c8, sc, 'idc')[0]) / 0.8
                sole_s = (recall(c0, sc, 'sole_source')[0] - recall(c8, sc, 'sole_source')[0]) / 0.8
                return ap_s, all_s, idc_s, sole_s

            point = slopes(scens)
            boots = []
            for _ in range(min(n_boot, 1000)):
                sc = list(rng.choice(scens, size=len(scens), replace=True))
                boots.append(slopes(sc))
            boots = np.array(boots, dtype=np.float64)
            names = ['AP', 'recall_all', 'recall_idc', 'recall_sole']
            for k, nm in enumerate(names):
                v = boots[:, k][~np.isnan(boots[:, k])]
                srows.append([mode, iou, 'slope', nm, point[k],
                              *(np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))])
            for k, nm in ((2, 'idc/AP'), (2, 'idc/all'), (3, 'sole/AP')):
                den = 0 if nm.endswith('AP') else 1
                with np.errstate(divide='ignore', invalid='ignore'):
                    rb = boots[:, k] / boots[:, den]
                rb = rb[np.isfinite(rb)]
                srows.append([mode, iou, 'ratio', nm, point[k] / point[den] if point[den] else np.nan,
                              *(np.percentile(rb, [2.5, 97.5]) if len(rb) else (np.nan, np.nan))])
    with open(os.path.join(args.out_dir, f'e6_slopes{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mode', 'iou', 'kind', 'what', 'value', 'ci_lo', 'ci_hi'])
        w.writerows(srows)
    print('E6 written')
    for r in srows:
        print('  ', r)

    if args.skip_e7:
        return
    # ---------------- E7
    t = time.time()
    idc_keys = defaultdict(set)
    for key, fr in labels.items():
        for r in fr['objects']:
            if r['idc']:
                idc_keys[key].add(r['id'])
    jobs = []
    for s in sorted({k[0] for k in labels}):
        by_run = {}
        for (mode, std), run in runs.items():
            by_run[(mode, std)] = [fr for fr in run['frames'] if fr['key'][0] == s and tuple(fr['key']) in labels]
        jobs.append((os.path.join(args.data_dir, s), cfg, by_run,
                     {k: v for k, v in idc_keys.items() if k[0] == s}, 0.5, score_thresh))
    res = []
    with Pool(args.workers) as pool:
        for part in pool.imap_unordered(e7_scenario, jobs):
            res += part
    with open(os.path.join(args.out_dir, 'e7_plans.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))
    for r in res:
        a = agg[(r['mode'], r['std'])][r['scenario']]
        a[0] += 1
        a[1] += int(r['at_fault'])
        a[2] += int(r['has_idc'])
        a[3] += int(r['has_idc'] and r['unsafe_wrt_idc'])
        a[4] += r['cost']
    out = []
    for (mode, std), per in sorted(agg.items()):
        scens = sorted(per)

        def rate(sc, i, j):
            n = sum(per[s][j] for s in sc)
            return sum(per[s][i] for s in sc) / n if n else float('nan')
        for nm, i, j in (('collision_rate', 1, 0), ('idc_unsafe_rate', 3, 2), ('mean_cost', 4, 0)):
            lo, hi = bootstrap(lambda s, i=i, j=j: rate(s, i, j), scens, n_boot, rng)
            out.append([mode, std, nm, rate(scens, i, j), lo, hi, sum(per[s][j] for s in scens)])
    with open(os.path.join(args.out_dir, 'e7_safety.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mode', 'noise', 'metric', 'value', 'ci_lo', 'ci_hi', 'n'])
        w.writerows(out)
    print(f'E7 written ({len(res)} plans, {time.time() - t:.0f}s)')
    for r in out:
        print('  ', r)


if __name__ == '__main__':
    main()
