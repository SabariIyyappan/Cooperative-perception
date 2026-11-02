# -*- coding: utf-8 -*-
"""
RQ1 (concentration) and RQ2 (attribution) tables for generated scenes (plan Phases B and D), from label_bench.py
labels. Reuses analyze_idc.concentration and its candidate rule; everything is split by scene type (hazard scenes).

RQ1
  value       share of positive CNS (safety value) held by IDC, redundant-critical and other shared objects,
              Lorenz curve and Gini over shared objects, by type and by time-to-conflict bin
  heuristics  AUROC and precision@k of each heuristic against IDC among sole-source objects (scene bootstrap),
              plus the per-frame miss rate: IDC objects not in their frame's top-k (k = 1, 3, 5) by the heuristic
RQ2
  attribution Shapley of each peer by placement mode (peer_follow_ego, peer_behind_hazard, peer_queue, ...) and by
              number of peers; share of a frame's value of cooperation held by its top peer
  redundancy  best k-peer coalition's share of the full value of cooperation, against k
Intervals are 95 % bootstrap over scenes.

Usage:
  python opencood/tools/idc_bench/analyze_rq12.py --labels ../results/idc_bench/E3/labels_pilot_s.pkl \
      --out_dir ../results/idc_bench/E4_pilot
"""

import argparse
import csv
import math
import os
import pickle
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from opencood.tools.idc.analyze_idc import candidates, concentration
from opencood.tools.idc.heuristics import HEURISTICS
from opencood.tools.idc_bench.analyze_bench import TTC_BINS
from opencood.tools.visrecall.analyze_visrecall import bootstrap

TOP_K = (1, 3, 5)


def gini(values):
    v = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0, None))
    if len(v) == 0 or v.sum() <= 0:
        return float('nan')
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


def ttc_bin(t):
    for hi, lo in TTC_BINS:
        if lo <= t < hi:
            return f'{hi}-{lo}s'
    return 'other'


def hazard_groups(L):
    """type -> scenes (hazard scenes only), plus 'all'."""
    g = defaultdict(list)
    for s, m in L['meta']['scenes'].items():
        if not m['benign']:
            g[m['type']].append(s)
            g['all'].append(s)
    return g


def by_scene(L):
    out = defaultdict(dict)
    for (s, ts), fr in L['frames'].items():
        out[s][ts] = fr
    return out


def ci(fn, scenes, rng, n_boot):
    lo, hi = bootstrap(fn, sorted(scenes), n_boot, rng)
    return fn(sorted(scenes)), lo, hi


# ------------------------------------------------------------------ RQ1: value concentration
def value_rows(L, S, rng, n_boot):
    cfg = L['meta']['cfg']
    rows, curves = [], {}

    def collect(scenes, tbin=None):
        out = []                                      # (cns, kind)
        for s in scenes:
            for fr in S[s].values():
                if fr['failed'] or (tbin and ttc_bin(fr['time_to_conflict']) != tbin):
                    continue
                for r in fr['objects']:
                    if r['removed'] and candidates(fr, r, cfg) and r['cls'] in ('sole_source', 'multi_source'):
                        kind = 'idc' if r['idc'] else 'redundant_critical' if r['redundant_critical'] else 'other'
                        out.append((max(r['cns'], 0.0), kind))
        return out

    def share(kind):
        def f(sc, tbin=None):
            v = collect(sc, tbin)
            tot = sum(c for c, _ in v)
            return sum(c for c, k in v if k == kind) / tot if tot > 0 else float('nan')
        return f

    for ty, scenes in sorted(hazard_groups(L).items()):
        for tbin in (None,) + tuple(f'{hi}-{lo}s' for hi, lo in TTC_BINS):
            v = collect(scenes, tbin)
            cns = [c for c, _ in v]
            top, frac, cum = concentration(cns)
            row = {'type': ty, 'ttc_bin': tbin or 'all', 'n_shared_objects': len(v),
                   'n_positive': int(sum(c > 1e-9 for c in cns)), 'sum_positive_cns': float(sum(cns)),
                   'gini': gini(cns), 'top1pct': top[0.01], 'top5pct': top[0.05], 'top10pct': top[0.10],
                   'n_idc': sum(k == 'idc' for _, k in v)}
            for kind in ('idc', 'redundant_critical', 'other'):
                val, lo, hi = ci(lambda sc, kind=kind, tbin=tbin: share(kind)(sc, tbin), scenes, rng, n_boot)
                row.update({f'share_{kind}': val, f'share_{kind}_lo': lo, f'share_{kind}_hi': hi})
            rows.append(row)
            if tbin is None:
                curves[ty] = (frac, cum)
    return rows, curves


# ------------------------------------------------------------------ RQ1: heuristics vs IDC
def heuristic_rows(L, S, rng, n_boot):
    cfg = L['meta']['cfg']
    rows = []
    for ty, scenes in sorted(hazard_groups(L).items()):
        data = {s: [(int(r['idc']), {h: r['h_' + h] for h in HEURISTICS})
                    for fr in S[s].values() for r in fr['objects']
                    if r['cls'] == 'sole_source' and candidates(fr, r, cfg)] for s in scenes}
        for h in HEURISTICS:
            def auc(sc, h=h):
                y = [l for s in sc for l, _ in data[s]]
                x = [v[h] for s in sc for _, v in data[s]]
                return roc_auc_score(y, x) if len(set(y)) == 2 else float('nan')
            y = np.array([l for s in scenes for l, _ in data[s]])
            x = np.array([v[h] for s in scenes for _, v in data[s]])
            k = int(y.sum())
            a, lo, hi = ci(auc, scenes, rng, n_boot)
            p_at_k = float(y[np.argsort(-x, kind='stable')[:k]].mean()) if k else float('nan')
            row = {'type': ty, 'heuristic': h, 'n_sole_source': len(y), 'n_idc': k, 'auroc': a, 'auroc_lo': lo,
                   'auroc_hi': hi, 'precision_at_k': p_at_k}
            # per-frame ranking among every candidate object the ego could be warned about
            for kk in TOP_K:
                miss, tot = 0, 0
                for s in scenes:
                    for fr in S[s].values():
                        objs = [r for r in fr['objects'] if candidates(fr, r, cfg)]
                        idc = [r for r in objs if r['idc']]
                        if not idc:
                            continue
                        order = sorted(objs, key=lambda r: -r['h_' + h])
                        top = {r['id'] for r in order[:kk]}
                        tot += len(idc)
                        miss += sum(r['id'] not in top for r in idc)
                row[f'miss_top{kk}'] = miss / tot if tot else float('nan')
            rows.append(row)
    return rows


# ------------------------------------------------------------------ RQ2: attribution and redundancy
def peer_modes(L, scene):
    return {str(p['id']): p['mode'] for p in L['meta']['scenes'][scene]['roles']['peers']}


def attribution_rows(L, S, rng, n_boot):
    rows = []
    for ty, scenes in sorted(hazard_groups(L).items()):
        def stats(sc):
            mass = defaultdict(float)
            for s in sc:
                modes = peer_modes(L, s)
                for fr in S[s].values():
                    if fr['failed']:
                        continue
                    for c, phi in fr['shapley'].items():
                        mass[modes.get(c, 'other')] += max(phi, 0.0)
            return mass
        tot = stats(scenes)
        allpos = sum(tot.values())
        for mode in sorted(tot):
            f = lambda sc, mode=mode: (lambda m: m[mode] / sum(m.values()) if sum(m.values()) > 0
                                       else float('nan'))(stats(sc))
            val, lo, hi = ci(f, scenes, rng, n_boot)
            npeer = sum(1 for s in scenes for c, m in peer_modes(L, s).items() if m == mode)
            rows.append({'type': ty, 'group': 'peer_mode', 'value': mode, 'n_peers_placed': npeer,
                         'positive_shapley': tot[mode], 'share': val, 'share_lo': lo, 'share_hi': hi})
        # top peer's share of value of cooperation, frames with positive value only
        top = [max(fr['shapley'].values()) / fr['value_coop'] for s in scenes for fr in S[s].values()
               if not fr['failed'] and fr['value_coop'] > 1e-9 and fr['shapley']]
        rows.append({'type': ty, 'group': 'top_peer_share', 'value': 'median', 'n_peers_placed': len(top),
                     'positive_shapley': allpos, 'share': float(np.median(top)) if top else float('nan'),
                     'share_lo': float(np.percentile(top, 25)) if top else float('nan'),
                     'share_hi': float(np.percentile(top, 75)) if top else float('nan')})
    return rows


def redundancy_rows(L, S):
    """Best k-peer coalition's share of the full value of cooperation (frames with positive value)."""
    rows = []
    for ty, scenes in sorted(hazard_groups(L).items()):
        acc = defaultdict(list)
        for s in scenes:
            for fr in S[s].values():
                if fr['failed'] or fr['value_coop'] <= 1e-9:
                    continue
                cc = fr['coalition_cost']
                base = cc[()]
                n = fr['n_peers']
                for k in range(n + 1):
                    best = min(c for C, c in cc.items() if len(C) == k)
                    acc[(n, k)].append((base - best) / fr['value_coop'])
        for (n, k), v in sorted(acc.items()):
            rows.append({'type': ty, 'n_peers': n, 'k': k, 'frames': len(v), 'mean_share': float(np.mean(v)),
                         'median_share': float(np.median(v))})
    return rows


def write(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args()
    with open(args.labels, 'rb') as f:
        L = pickle.load(f)
    S = by_scene(L)
    rng = np.random.default_rng(L['meta']['cfg']['seed'])
    os.makedirs(args.out_dir, exist_ok=True)
    val, curves = value_rows(L, S, rng, args.n_boot)
    tables = {'rq1_value.csv': val, 'rq1_heuristics.csv': heuristic_rows(L, S, rng, args.n_boot),
              'rq2_attribution.csv': attribution_rows(L, S, rng, args.n_boot), 'rq2_redundancy.csv': redundancy_rows(L, S)}
    for name, rows in tables.items():
        write(rows, os.path.join(args.out_dir, name))
        print(f'--- {name}')
        for r in rows:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith(('_lo', '_hi'))})
    with open(os.path.join(args.out_dir, 'rq1_lorenz.pkl'), 'wb') as f:
        pickle.dump(curves, f)


if __name__ == '__main__':
    main()
