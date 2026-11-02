# -*- coding: utf-8 -*-
"""
Decision-level metrics across models (brief Section 7; plan Track R3), from run_bench.py / run_bench_heal.py dumps
and label_bench.py labels.

  earliness     per IDC event (scene, object): lead time = time to conflict at the first frame where the object
                is matched in `persist` consecutive frames (one-frame flickers do not count). Reported: median lead
                and the share detected at least 2 s before the conflict (never detected = not early)
  idc_recall    share of IDC object-frames matched (score >= threshold), as analyze_bench
  ranking       Kendall tau between the model ranking by AP@0.7 and by each decision-level metric, with a 95 %
                bootstrap interval over scenes (models re-ranked on every resample)

Usage:
  python opencood/tools/idc_bench/metrics.py --labels ../results/idc_bench/E3/labels_pilot_s.pkl \
      --dumps ../results/idc_bench/E3/dumps ../results/idc_bench/E5/dumps --out_dir ../results/idc_bench/E5
"""

import argparse
import csv
import math
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau

from opencood.tools.visrecall.analyze_visrecall import load_runs

IOU = 0.7
EARLY_S = 2.0


def stable_onset(hits, persist):
    """hits: list of bools in frame order -> index of the first frame starting `persist` consecutive hits."""
    run = 0
    for i, h in enumerate(hits):
        run = run + 1 if h else 0
        if run == persist:
            return i - persist + 1
    return None


def idc_events(labels, scenes=None):
    """(scene, object id) of every IDC object, with its scene's conflict timing."""
    ev = set()
    for (s, ts), fr in labels['frames'].items():
        if scenes is not None and s not in scenes:
            continue
        for r in fr['objects']:
            if r['idc']:
                ev.add((s, r['id']))
    return ev


def conflict_counts(labels, dt=0.1):
    """scene -> conflict tick, recovered from any labelled frame (time_to_conflict = (tick - ts) * dt / 2)."""
    out = {}
    for (s, ts), fr in labels['frames'].items():
        out.setdefault(s, int(round(int(ts) + fr['time_to_conflict'] * 2 / dt)))
    return out


def detected(fr, oid, iou, score_thresh):
    m = fr['matches'][iou]
    return bool(np.any((m['gt_id'] == oid) & (m['score'] >= score_thresh)))


def earliness(run, labels, iou=IOU, persist=3, score_thresh=0.2, dt=0.1):
    """Rows per IDC event: lead time (s before the conflict) of the first stable detection, or -inf."""
    by_scene = defaultdict(dict)
    for fr in run['frames']:
        by_scene[fr['key'][0]][fr['key'][1]] = fr
    conflict = conflict_counts(labels, dt)
    rows = []
    for s, oid in sorted(idc_events(labels)):
        frs = by_scene.get(s, {})
        tss = sorted(frs)
        hits = [detected(frs[t], oid, iou, score_thresh) for t in tss]
        k = stable_onset(hits, persist)
        if k is None:
            lead = -math.inf
        else:
            cc = conflict[s]
            lead = (cc - int(tss[k])) * dt / 2 if cc is not None else math.nan
        rows.append({'scene': s, 'id': oid, 'lead_s': lead, 'early': bool(lead >= EARLY_S)})
    return rows


def idc_recall(run, labels, scenes, iou=IOU, score_thresh=0.2):
    n = hit = 0
    frs = {tuple(f['key']): f for f in run['frames']}
    for key, fr in labels['frames'].items():
        if key[0] not in scenes or key not in frs:
            continue
        for r in fr['objects']:
            if r['idc']:
                n += 1
                hit += detected(frs[key], r['id'], iou, score_thresh)
    return hit / n if n else math.nan


def ap_scenes(run, scenes, iou=IOU):
    """AP at iou over the frames of the given scenes (VOC-style, as eval_utils)."""
    from opencood.utils.eval_utils import calculate_ap
    stat = {iou: {'tp': [], 'fp': [], 'gt': 0, 'score': []}}
    for fr in run['frames']:
        if fr['key'][0] not in scenes:
            continue
        m = fr['matches'][iou]
        stat[iou]['score'] += m['score'].tolist()
        stat[iou]['tp'] += m['tp'].tolist()
        stat[iou]['fp'] += (1 - m['tp']).tolist()
        stat[iou]['gt'] += len(fr['gt_ids'])
    return calculate_ap(stat, iou)[0] if stat[iou]['gt'] else math.nan


def model_metrics(runs, labels, scenes):
    out = {}
    ev_scenes = set(scenes)
    for name, run in runs.items():
        e = [r for r in earliness(run, labels) if r['scene'] in ev_scenes]
        leads = [r['lead_s'] for r in e]
        out[name] = {'ap70': ap_scenes(run, ev_scenes), 'idc_recall': idc_recall(run, labels, ev_scenes),
                     'early_share': float(np.mean([r['early'] for r in e])) if e else math.nan,
                     'median_lead_s': float(np.median(leads)) if leads else math.nan}
    return out


def kendall(a, b):
    names = [n for n in a if not (math.isnan(a[n]) or math.isnan(b[n]))]
    if len(names) < 3:
        return math.nan
    return float(kendalltau([a[n] for n in names], [b[n] for n in names])[0])


def ranking_rows(runs, labels, scenes, rng, n_boot, extra=None):
    """Kendall tau of AP@0.7 vs each metric. extra: {metric: {model: value}} (e.g. closed-loop crashes, negated)."""
    full = model_metrics(runs, labels, scenes)
    metrics = ['idc_recall', 'early_share', 'median_lead_s']
    rows = []
    boots = defaultdict(list)
    scenes = sorted(scenes)
    for _ in range(n_boot):
        samp = list(rng.choice(scenes, size=len(scenes), replace=True))
        mm = model_metrics(runs, labels, samp)
        for m in metrics:
            boots[m].append(kendall({n: v['ap70'] for n, v in mm.items()}, {n: v[m] for n, v in mm.items()}))
    for m in metrics:
        t = kendall({n: v['ap70'] for n, v in full.items()}, {n: v[m] for n, v in full.items()})
        b = np.array([x for x in boots[m] if not math.isnan(x)])
        rows.append({'metric': m, 'kendall_tau_vs_ap70': t, 'n_models': len(full),
                     'ci_lo': float(np.percentile(b, 2.5)) if len(b) else math.nan,
                     'ci_hi': float(np.percentile(b, 97.5)) if len(b) else math.nan})
    for m, vals in (extra or {}).items():
        rows.append({'metric': m, 'kendall_tau_vs_ap70': kendall({n: v['ap70'] for n, v in full.items()}, vals),
                     'n_models': len(vals), 'ci_lo': math.nan, 'ci_hi': math.nan})
    return full, rows


def write(rows, path):
    if rows:
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--dumps', nargs='+', required=True, help='dump roots (<mode>/noise_x/frames.pkl)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--noise', type=float, default=0.0)
    ap.add_argument('--types', nargs='*', default=None, help='scene types (hazard scenes); default all with IDC')
    ap.add_argument('--n_boot', type=int, default=500)
    args = ap.parse_args()
    with open(args.labels, 'rb') as f:
        L = pickle.load(f)
    runs = {}
    for d in args.dumps:
        for (mode, std), run in load_runs(d).items():
            if std == args.noise:
                runs[mode] = run
    ev = idc_events(L)
    scenes = sorted({s for s, m in L['meta']['scenes'].items() if not m['benign'] and
                     (args.types is None or m['type'] in args.types) and
                     (args.types is not None or any(e[0] == s for e in ev))})
    rng = np.random.default_rng(L['meta']['cfg']['seed'])
    full, rank = ranking_rows(runs, L, scenes, rng, args.n_boot)
    os.makedirs(args.out_dir, exist_ok=True)
    write([dict(model=n, **v) for n, v in sorted(full.items())], os.path.join(args.out_dir, 'models.csv'))
    write(rank, os.path.join(args.out_dir, 'ranking.csv'))
    erows = [dict(model=n, **r) for n, run in runs.items() for r in earliness(run, L)]
    write(erows, os.path.join(args.out_dir, 'earliness.csv'))
    for n, v in sorted(full.items()):
        print(n, {k: round(x, 3) for k, x in v.items()})
    for r in rank:
        print(r)


if __name__ == '__main__':
    main()
