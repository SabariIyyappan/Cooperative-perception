# -*- coding: utf-8 -*-
"""
v3 metrics (brief §3) from inference dumps (visrecall/run_visrecall_sweep.py, idc_bench/run_bench*.py:
<dump_dir>/<model>/noise_<std>/frames.pkl) and planner-free labels (label_v3.py).

Matching criteria ('crit'):
  iou0.5, iou0.7   the greedy OpenCOOD matching stored in each dump frame (identical to the library)
  cd2.0            greedy by descending score; a prediction matches the nearest unmatched GT whose BEV centre is
                   within centre_dist_m (avoids the IoU-0.7 latency artifact, v2 E6)

Metrics per model (and per group of scenes), each with a 95 % bootstrap interval resampled by scene:
  ap_<crit>          standard AP (VOC all-point, as eval_utils) over all GT in the dump
  idcap_<crit>       AP with only IDC objects as GT, over the frames that contain at least one IDC object;
                     predictions matched to non-IDC GT are ignored ("don't care"); only unmatched predictions in
                     those frames are false positives
  cwap<w>_<crit>     criticality-weighted AP: GT weight 1, IDC GT weight w (weights pre-registered in v3_config);
                     recall is weighted, precision counts predictions; connected-car bodies are don't-care
  rec_idc_<crit>     share of IDC object-frames matched by a prediction with score >= score_thresh
  rec_peeronly_<crit> recall on non-CAV objects hidden from the ego and seen by >= 1 peer (ARCV-style)
  rec_<C>_<crit>     recall per labelled condition C1..C4 (all objects) and rec_conflict_<C> (staged conflict vehicle)
  rec_all_<crit>     recall over every non-CAV object-frame
  early_med_s, early_share   per IDC event (scene, id): lead = interaction time - first stable detection at or
                     after the event's first IDC frame (matched in `earliness_persist_frames` consecutive frames,
                     crit earliness_crit); never = -inf
  idc_share          share of non-CAV GT object-frames in the dump that are IDC (measured, never padded)
Ranking agreement: Kendall tau between model rankings by ap_iou0.7 and by each IDC metric, with bootstrap CI.

Usage:
  python opencood/tools/idc_v3/metrics_v3.py --labels ../results/idc_v3/P3/labels_v3_pilot.pkl \
      --dumps ../results/idc_v3/P3/dumps --out_dir ../results/idc_v3/P3/metrics [--group_by template]
"""

import argparse
import csv
import math
import os
import pickle
from collections import defaultdict

import numpy as np

from opencood.tools.idc_v3.label_v3 import load_cfg

IOU_CRITS = ('iou0.5', 'iou0.7')


# ---------------------------------------------------------------------------------------------- matching
def centres(corners):
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 8, 3)
    return c[:, :4, :2].mean(axis=1)


def match_centre(pred_corners, pred_score, gt_corners, gt_ids, radius):
    """Greedy by descending score -> (score sorted desc, matched gt id or -1)."""
    s = np.asarray(pred_score, dtype=np.float64).reshape(-1)
    order = np.argsort(-s)
    out = np.full(len(s), -1, dtype=np.int64)
    if len(s) and len(gt_ids):
        pc, gc = centres(pred_corners)[order], centres(gt_corners)
        free = np.ones(len(gt_ids), dtype=bool)
        for i in range(len(order)):
            d = np.linalg.norm(gc - pc[i], axis=1)
            d[~free] = np.inf
            k = int(np.argmin(d))
            if d[k] <= radius:
                out[i] = int(gt_ids[k])
                free[k] = False
    return s[order], out


EXTRA_CRITS = {}    # name -> fn(frame, radius) -> (scores desc, gt id or -1); filled by idc_v4.metrics_ext


def frame_matches(fr, crit, radius):
    if crit in IOU_CRITS:
        m = fr['matches'][float(crit[3:])]
        return np.asarray(m['score'], dtype=np.float64), np.asarray(m['gt_id'], dtype=np.int64)
    if crit in EXTRA_CRITS:
        return EXTRA_CRITS[crit](fr, radius)
    return match_centre(fr['pred_corners'], fr['pred_score'], fr['gt_corners'], fr['gt_ids'], radius)


# ---------------------------------------------------------------------------------------------- AP
def voc_ap(scores, tp_w, is_fp, total_w):
    """All-point VOC AP; tp_w weight of each true positive (0 for FP), is_fp 1 for FP; ignored preds removed."""
    if total_w <= 0:
        return math.nan
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores), kind='stable')
    tpw, fp = np.asarray(tp_w, dtype=np.float64)[o], np.asarray(is_fp, dtype=np.float64)[o]
    tpc = np.cumsum(tpw > 0)
    rec = np.cumsum(tpw) / total_w
    prec = tpc / np.maximum(tpc + np.cumsum(fp), 1e-12)
    mrec = np.r_[0.0, rec, 1.0]
    mpre = np.r_[0.0, prec, 0.0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))


def voc_ap_sorted(tpw, fp, w, total_w):
    """voc_ap on predictions already sorted by descending score, each scaled by a scene multiplicity w."""
    if total_w <= 0:
        return math.nan
    if len(tpw) == 0:
        return 0.0
    tpc = np.cumsum((tpw > 0) * w)
    rec = np.cumsum(tpw * w) / total_w
    prec = tpc / np.maximum(tpc + np.cumsum(fp * w), 1e-12)
    mrec = np.r_[0.0, rec, 1.0]
    mpre = np.maximum.accumulate(np.r_[0.0, prec, 0.0][::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))


# ---------------------------------------------------------------------------------------------- tables
class SceneTable:
    """Per-scene arrays for one model, so bootstrap resamples only concatenate."""

    def __init__(self):
        self.pred = defaultdict(lambda: {'score': [], 'gid': [], 'frame': []})   # crit -> lists
        self.gt = []         # rows: (frame idx, gt id, is_cav, idc, hidden&peers, cond, is_conflict)
        self.n_gt = 0        # library GT count (all GT boxes in the dump)
        self.det = defaultdict(dict)    # crit -> {(frame idx, gt id): best matched score}
        self.frames = []     # (ts, time)


def build_tables(run, labels, crits, radius):
    by_key = labels['frames']
    tables = defaultdict(SceneTable)
    labelled = {k[0] for k in by_key}
    missing = 0
    for fr in run['frames']:
        key = tuple(fr['key'])
        lab = by_key.get(key)
        if lab is None:         # e.g. clip end with too little future: kept for standard AP, never IDC
            missing += 1
            if key[0] not in labelled:
                continue        # scene not labelled at all
        tb = tables[key[0]]
        fi = len(tb.frames)
        tb.frames.append((key[1], lab['time'] if lab else math.nan))
        lo = {r['id']: r for r in lab['objects']} if lab else {}
        gids = [int(g) for g in fr['gt_ids']]
        tb.n_gt += len(gids)
        for g in gids:
            r = lo.get(g)
            if r is None:       # unlabelled frame, or GT box not among labelled objects: ordinary object
                tb.gt.append((fi, g, False, False, False, 'nolabel' if lab is None else 'bg', False))
                continue
            tb.gt.append((fi, g, r['is_cav'], r['idc'], (r['hidden'] and r['n_peers'] >= 1 and not r['is_cav']),
                          r['cond'], r['role'] == 'conflict'))
        for c in crits:
            s, gid = frame_matches(fr, c, radius)
            p = tb.pred[c]
            p['score'].append(s)
            p['gid'].append(gid)
            p['frame'].append(np.full(len(s), fi))
            for sc, g in zip(s, gid):
                if g >= 0:
                    tb.det[c][(fi, int(g))] = max(sc, tb.det[c].get((fi, int(g)), -1.0))
    for tb in tables.values():
        for c in crits:
            p = tb.pred[c]
            for k in ('score', 'gid', 'frame'):
                p[k] = np.concatenate(p[k]) if p[k] else np.zeros(0)
        tb.gt = np.array(tb.gt, dtype=object).reshape(-1, 7)
    return dict(tables), missing


# ---------------------------------------------------------------------------------------------- metrics
def gt_flags(tb):
    g = tb.gt
    if len(g) == 0:
        z = np.zeros(0, dtype=bool)
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), z, z, z, np.zeros(0, dtype=object), z
    return (g[:, 0].astype(np.int64), g[:, 1].astype(np.int64), g[:, 2].astype(bool), g[:, 3].astype(bool),
            g[:, 4].astype(bool), g[:, 5], g[:, 6].astype(bool))


def scene_ap_parts(tb, crit, weights):
    """Concatenable parts per AP family for one scene."""
    fidx, gid, is_cav, idc, _, _, _ = gt_flags(tb)
    key_idc = set(zip(fidx[idc].tolist(), gid[idc].tolist()))
    key_cav = set(zip(fidx[is_cav].tolist(), gid[is_cav].tolist()))
    p = tb.pred[crit]
    sc, pg, pf = p['score'], p['gid'].astype(np.int64), p['frame'].astype(np.int64)
    matched = pg >= 0
    pk = list(zip(pf.tolist(), pg.tolist()))
    p_idc = np.array([k in key_idc for k in pk], dtype=bool) & matched
    p_cav = np.array([k in key_cav for k in pk], dtype=bool) & matched
    parts = {'ap': (sc, matched.astype(float), ~matched, tb.n_gt)}
    idc_frames = set(fidx[idc].tolist())
    in_idc_frame = np.array([f in idc_frames for f in pf.tolist()], dtype=bool)
    keep = (~matched | p_idc) & in_idc_frame
    parts['idcap'] = (sc[keep], p_idc[keep].astype(float), ~matched[keep], int(idc.sum()))
    n_ord = int((~idc & ~is_cav).sum())
    for w in weights:
        keep = ~p_cav
        tpw = np.where(p_idc, float(w), np.where(matched, 1.0, 0.0))[keep]
        parts[f'cwap{w}'] = (sc[keep], tpw, ~matched[keep], n_ord + w * int(idc.sum()))
    return parts


def scene_recall_parts(tb, crit, thr):
    """{metric: (hits, n)} for one scene."""
    fidx, gid, is_cav, idc, peeronly, cond, conflict = gt_flags(tb)
    det = tb.det[crit]
    hit = np.array([det.get((f, g), -1.0) >= thr for f, g in zip(fidx.tolist(), gid.tolist())], dtype=bool)
    out = {'idc': (int((hit & idc).sum()), int(idc.sum())),
           'peeronly': (int((hit & peeronly).sum()), int(peeronly.sum())),
           'all': (int((hit & ~is_cav).sum()), int((~is_cav).sum()))}
    for c in ('C1', 'C2', 'C3', 'C4'):
        m = cond == c
        out[c] = (int((hit & m).sum()), int(m.sum()))
        mc = m & conflict
        out['conflict_' + c] = (int((hit & mc).sum()), int(mc.sum()))
    return out


def scene_events(tb, labels_frames, scene, crit, thr, persist):
    """Lead times (s) of IDC events in one scene."""
    det = tb.det[crit]
    times = np.array([t for _, t in tb.frames])
    order = [int(k) for k in np.argsort(times) if np.isfinite(times[k])]
    events = defaultdict(list)          # id -> interaction times (absolute)
    first = {}                          # id -> time of the event's first IDC frame
    for fi, (ts, t) in enumerate(tb.frames):
        if (scene, ts) not in labels_frames:
            continue
        for r in labels_frames[(scene, ts)]['objects']:
            if r['idc'] and math.isfinite(r['t_int']):
                events[r['id']].append(t + r['t_int'])
                first[r['id']] = min(first.get(r['id'], math.inf), t)
    leads = []
    for oid, tint in events.items():
        t_i = float(np.median(tint))
        run, onset = 0, None
        for k in order:
            if times[k] < first[oid]:
                continue                # detections before the event (V not yet critical) do not count
            if times[k] > t_i:
                break
            run = run + 1 if det.get((int(k), oid), -1.0) >= thr else 0
            if run == persist:
                onset = order[order.index(k) - persist + 1]
                break
        leads.append(t_i - times[onset] if onset is not None else -math.inf)
    return leads


def compute(tables, labels, scenes, cfg, crits):
    """Per-scene parts for all metrics -> dict(metric -> per-scene contributions)."""
    thr = cfg['score_thresh']
    per = {}
    for s in scenes:
        tb = tables[s]
        d = {}
        for c in crits:
            for fam, part in scene_ap_parts(tb, c, cfg['crit_weights']).items():
                d[f'{fam}_{c}'] = ('ap', part)
            for k, v in scene_recall_parts(tb, c, thr).items():
                d[f'rec_{k}_{c}'] = ('rec', v)
        d['early'] = ('early', scene_events(tb, labels['frames'], s, cfg.get('earliness_crit', 'iou0.5'), thr,
                                            cfg['earliness_persist_frames']))
        fidx, gid, is_cav, idc, _, _, _ = gt_flags(tb)
        d['idc_share'] = ('rec', (int(idc.sum()), int((~is_cav).sum())))
        per[s] = d
    return per


def aggregate(per, scenes, early_s):
    out = {}
    if not scenes:
        return out
    names = per[scenes[0]].keys()
    for m in names:
        kind = per[scenes[0]][m][0]
        if kind == 'ap':
            parts = [per[s][m][1] for s in scenes]
            out[m] = voc_ap(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                            np.concatenate([p[2] for p in parts]), sum(p[3] for p in parts))
        elif kind == 'rec':
            h = sum(per[s][m][1][0] for s in scenes)
            n = sum(per[s][m][1][1] for s in scenes)
            out[m] = h / n if n else math.nan
        else:       # 'early' keeps the v3 names; other lead-time entries (idc_v4) are prefixed with their key
            leads = [x for s in scenes for x in per[s][m][1]]
            pfx, nk = ('early', 'n_events') if m == 'early' else (m, m + '_n')
            out[pfx + '_med_s'] = float(np.median(leads)) if leads else math.nan
            out[pfx + '_share'] = float(np.mean([x >= early_s for x in leads])) if leads else math.nan
            out[nk] = len(leads)
    return out


def bootstrap(per_by_model, scenes, reps, seed, early_s):
    """Scene bootstrap. A resample is a vector of scene multiplicities; AP inputs are concatenated and sorted once
    per model and metric, so each resample is a few weighted cumulative sums (same values as aggregate() on the
    resampled scene list, up to the order of exactly tied scores)."""
    rng = np.random.default_rng(seed)
    scenes = list(scenes)
    n = len(scenes)
    samples = defaultdict(lambda: defaultdict(list))
    if not n or not reps:
        return samples
    pre = {}
    for model, per in per_by_model.items():
        pm = {}
        for m, (kind, _) in per[scenes[0]].items():
            if kind == 'ap':
                parts = [per[s][m][1] for s in scenes]
                sc = np.concatenate([np.asarray(p[0], dtype=np.float64) for p in parts])
                o = np.argsort(-sc, kind='stable')
                sidx = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)]).astype(np.int64)[o]
                tpw = np.concatenate([np.asarray(p[1], dtype=np.float64) for p in parts])[o]
                fp = np.concatenate([np.asarray(p[2], dtype=np.float64) for p in parts])[o]
                pm[m] = ('ap', sidx, tpw, fp, np.array([p[3] for p in parts], dtype=np.float64))
            elif kind == 'rec':
                pm[m] = ('rec', np.array([per[s][m][1][0] for s in scenes], dtype=np.float64),
                         np.array([per[s][m][1][1] for s in scenes], dtype=np.float64))
            else:
                leads = [np.asarray(per[s][m][1], dtype=np.float64) for s in scenes]
                pm[m] = ('early', np.concatenate(leads) if leads else np.zeros(0),
                         np.concatenate([np.full(len(l), i) for i, l in enumerate(leads)]).astype(np.int64))
        pre[model] = pm
    for _ in range(reps):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        for model, pm in pre.items():
            out = samples[model]
            for m, v in pm.items():
                if v[0] == 'ap':
                    out[m].append(voc_ap_sorted(v[2], v[3], cnt[v[1]], float(cnt @ v[4])))
                elif v[0] == 'rec':
                    tot = float(cnt @ v[2])
                    out[m].append(float(cnt @ v[1]) / tot if tot else math.nan)
                else:
                    pfx, nk = ('early', 'n_events') if m == 'early' else (m, m + '_n')
                    w = cnt[v[2]]
                    k = w.sum()
                    if k:
                        order = np.argsort(v[1])
                        cw = np.cumsum(w[order])
                        med = float(v[1][order][np.searchsorted(cw, k / 2.0)]) if k % 2 else \
                            0.5 * (v[1][order][np.searchsorted(cw, k / 2.0)] +
                                   v[1][order][np.searchsorted(cw, k / 2.0 + 1)])
                        out[pfx + '_med_s'].append(float(med))
                        out[pfx + '_share'].append(float(w @ (v[1] >= early_s)) / k)
                    else:
                        out[pfx + '_med_s'].append(math.nan)
                        out[pfx + '_share'].append(math.nan)
                    out[nk].append(int(k))
    return samples


def ci(xs):
    xs = np.asarray([x for x in xs if not (isinstance(x, float) and math.isnan(x))], dtype=np.float64)
    xs = xs[np.isfinite(xs)]
    if len(xs) == 0:
        return math.nan, math.nan
    return float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))


def kendall(a, b):
    from scipy.stats import kendalltau
    names = [n for n in a if np.isfinite(a.get(n, math.nan)) and np.isfinite(b.get(n, math.nan))]
    if len(names) < 3:
        return math.nan
    return float(kendalltau([a[n] for n in names], [b[n] for n in names])[0])


RANK_METRICS = ('idcap_iou0.5', 'idcap_cd2.0', 'rec_idc_iou0.5', 'rec_idc_cd2.0', 'early_share')


def load_runs(dirs):
    import glob
    runs = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, '*', 'noise_*', 'frames.pkl'))):
            name = path.split(os.sep)[-3] + ('' if path.endswith('noise_0/frames.pkl') else '@' + path.split(os.sep)[-2])
            with open(path, 'rb') as f:
                runs[name] = pickle.load(f)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--dumps', nargs='+', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--group_by', nargs='*', default=[], help='scene-meta keys from the labels (e.g. template '
                    'target_condition occluder_kind); each key gives its own groups, a+b gives joint groups')
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--reps', type=int, default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    reps = args.reps if args.reps is not None else cfg['bootstrap_reps']
    crits = list(IOU_CRITS) + [f"cd{cfg['centre_dist_m']}"]
    with open(args.labels, 'rb') as f:
        labels = pickle.load(f)
    runs = load_runs(args.dumps)
    if args.models:
        runs = {k: v for k, v in runs.items() if k in args.models}
    per_by_model, scene_sets = {}, None
    for name, run in runs.items():
        tables, missing = build_tables(run, labels, crits, cfg['centre_dist_m'])
        if missing:
            print(f'{name}: {missing} dump frames without labels (standard AP only)')
        sc = set(tables)
        scene_sets = sc if scene_sets is None else scene_sets & sc
        per_by_model[name] = (tables, compute(tables, labels, sorted(tables), cfg, crits))
    scenes_all = sorted(scene_sets or [])
    groups = {'all': scenes_all}
    info = labels['meta'].get('scenes', {})
    for key in args.group_by:
        parts = key.split('+')
        for s in scenes_all:
            val = '+'.join(f'{p}={info.get(s, {}).get(p)}' for p in parts)
            groups.setdefault(val, []).append(s)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, rank_rows = [], []
    if not scenes_all:
        raise SystemExit('no scene has both labels and dump frames (check that labels and dumps use the same data)')
    for gname, scenes in groups.items():
        per = {m: v[1] for m, v in per_by_model.items()}
        point = {m: aggregate(p, scenes, cfg['earliness_early_s']) for m, p in per.items()}
        boot = bootstrap(per, scenes, reps, cfg['bootstrap_seed'], cfg['earliness_early_s'])
        for m, vals in point.items():
            for k, v in vals.items():
                lo, hi = ci(boot[m][k]) if reps else (math.nan, math.nan)
                rows.append({'group': gname, 'model': m, 'metric': k, 'value': v, 'lo': lo, 'hi': hi,
                             'n_scenes': len(scenes)})
        base = {m: point[m].get('ap_iou0.7', math.nan) for m in point}
        for k in RANK_METRICS:
            other = {m: point[m].get(k, math.nan) for m in point}
            taus = [kendall({m: boot[m]['ap_iou0.7'][i] for m in point}, {m: boot[m][k][i] for m in point})
                    for i in range(reps)] if reps else []
            lo, hi = ci(taus)
            rank_rows.append({'group': gname, 'metric': k, 'tau_vs_ap70': kendall(base, other), 'lo': lo, 'hi': hi,
                              'n_models': len(point)})
    for fname, rr in (('metrics.csv', rows), ('ranking.csv', rank_rows)):
        if not rr:
            continue
        with open(os.path.join(args.out_dir, fname), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader()
            w.writerows(rr)
    print(f'{len(runs)} models, {len(scenes_all)} scenes -> {args.out_dir}')


if __name__ == '__main__':
    main()
