# -*- coding: utf-8 -*-
"""
Phase 0 side outputs (non-gating, brief §8):
  census     per labelled dataset: frames, non-CAV object-frames, IDC object-frames and share, IDC events
             (scene, id), condition counts, frames with partial futures; 95 % bootstrap by scene on the IDC share
  agreement  v3 planner-free labels vs v2 PDM-Closed labels on the same frames (S2 pooled): confusion,
             precision and recall of v3 IDC against v2 IDC, AUROC of the timing score (-t_int) for v2 IDC among
             the v2 sole-source objects, and the same against v2 safety_critical

Usage:
  python opencood/tools/idc_v3/phase0_report.py census --labels opv2v_test=../results/idc_v3/P0/labels_v3_opv2v_test.pkl ... \
      --out ../results/idc_v3/P0/census_v3.csv
  python opencood/tools/idc_v3/phase0_report.py agreement --v3 ../results/idc_v3/P0/labels_v3_s2_pooled.pkl \
      --v2 ../results/idc_bench/S2_pooled/labels_pooled.pkl --out ../results/idc_v3/P0/agreement_v2pdm.csv
"""

import argparse
import csv
import math
import pickle
from collections import Counter, defaultdict

import numpy as np

CONDS = ('C0', 'C1', 'C2', 'C3', 'C4')


def scene_of(key):
    return key[0]


def census_rows(name, L, reps=2000, seed=303):
    per = defaultdict(lambda: [0, 0])           # scene -> [idc, non-cav]
    cond = Counter()
    events = set()
    roles = Counter()
    partial = 0
    for key, fr in L['frames'].items():
        partial += fr.get('partial_future', False)
        for r in fr['objects']:
            if r['is_cav']:
                continue
            per[scene_of(key)][1] += 1
            cond[r['cond']] += 1
            if r['idc']:
                per[scene_of(key)][0] += 1
                events.add((key[0], r['id']))
                roles[r.get('role', 'other')] += 1
    scenes = sorted(per)
    a = np.array([per[s] for s in scenes], dtype=np.float64).reshape(-1, 2)
    share = a[:, 0].sum() / max(a[:, 1].sum(), 1)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        i = rng.integers(0, len(scenes), len(scenes))
        bs.append(a[i, 0].sum() / max(a[i, 1].sum(), 1))
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (math.nan, math.nan))
    n_idc = int(a[:, 0].sum())
    row = {'dataset': name, 'scenes': len(scenes), 'frames': len(L['frames']), 'partial_future_frames': partial,
           'object_frames': int(a[:, 1].sum()), 'idc_object_frames': n_idc, 'idc_share_pct': 100 * share,
           'ci_lo_pct': 100 * lo, 'ci_hi_pct': 100 * hi, 'idc_events': len(events),
           'scenes_with_idc': int((a[:, 0] > 0).sum()),
           'idc_staged_conflict_share': roles['conflict'] / n_idc if n_idc else math.nan}
    for c in CONDS:
        row[f'n_{c}'] = cond[c]
    return row


def auroc(pos_scores, neg_scores):
    p, n = np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return math.nan
    s = np.concatenate([p, n])
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def agreement(v3, v2):
    out = []
    for target in ('idc', 'safety_critical'):
        tp = fp = fn = tn = 0
        pos, neg = [], []
        n_common = 0
        for key, fr2 in v2['frames'].items():
            fr3 = v3['frames'].get(key)
            if fr3 is None:
                continue
            o3 = {r['id']: r for r in fr3['objects']}
            for r2 in fr2['objects']:
                if r2['is_cav'] or r2['id'] not in o3:
                    continue
                r3 = o3[r2['id']]
                n_common += 1
                y2 = bool(r2[target])
                y3 = bool(r3['idc']) if target == 'idc' else bool(r3['interacts'])
                tp += y2 and y3
                fp += (not y2) and y3
                fn += y2 and not y3
                tn += (not y2) and not y3
                if r2['cls'] == 'sole_source' or target == 'safety_critical':
                    sc = -r3['t_int'] if r3['path_conflict'] and math.isfinite(r3['t_int']) else -1e6
                    (pos if y2 else neg).append(sc)
        out.append({'v2_target': target, 'v3_label': 'idc' if target == 'idc' else 'interacts',
                    'object_frames': n_common, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                    'precision': tp / (tp + fp) if tp + fp else math.nan,
                    'recall': tp / (tp + fn) if tp + fn else math.nan,
                    'auroc_timing': auroc(pos, neg), 'n_pos_auroc': len(pos), 'n_neg_auroc': len(neg)})
    return out


def write(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('census')
    c.add_argument('--labels', nargs='+', required=True)
    c.add_argument('--out', required=True)
    a = sub.add_parser('agreement')
    a.add_argument('--v3', required=True)
    a.add_argument('--v2', required=True)
    a.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'census':
        rows = []
        for item in args.labels:
            name, path = item.split('=', 1)
            with open(path, 'rb') as f:
                rows.append(census_rows(name, pickle.load(f)))
        write(rows, args.out)
    else:
        with open(args.v3, 'rb') as f:
            v3 = pickle.load(f)
        with open(args.v2, 'rb') as f:
            v2 = pickle.load(f)
        write(agreement(v3, v2), args.out)


if __name__ == '__main__':
    main()
