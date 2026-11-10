# -*- coding: utf-8 -*-
"""
Environment match against OPV2V (brief §1.3): side-by-side distributions of
  points      LiDAR points per frame per agent (PCD header, no point parsing)
  objects     objects per frame in the ego's yaml `vehicles` (OPV2V's hit-filtered rule)
  obj_dist    ego -> object centre distance [m]
  peer_dist   ego -> connected-peer distance [m] (lidar poses)
  speed       object speed [m/s] (yaml), and ego_speed
for a reference dataset (OPV2V test) and any number of generated sets. The model-side checks (AP@0.7 of CoAlign
within 5 points of 0.915, HEAL peer-only recall) come from metrics_v3 on the same scenes.

Output in --out_dir: env_stats.csv (quantiles per set and metric, KS distance to the reference, and whether the
set's median lies inside the reference's 5-95 % range), env_hist.png.

Usage:
  python opencood/tools/idc_v3/env_match.py --ref opv2v_test=dataset/OPV2V/test \
      --sets plain=../data/idc_v3/plain x1_pilot=../data/idc_v3/x1_pilot --out_dir ../results/idc_v3/P1/env
"""

import argparse
import csv
import math
import os
from multiprocessing import Pool

import numpy as np

from opencood.tools.idc.scene_builder import cav_order, load_yaml_fast

METRICS = ('points', 'objects', 'obj_dist', 'peer_dist', 'speed', 'ego_speed')
KMH = 1 / 3.6


def pcd_points(path):
    with open(path, 'rb') as f:
        for _ in range(12):
            line = f.readline()
            if line.startswith(b'POINTS'):
                return int(line.split()[1])
    return None


def scene_stats(job):
    scen_dir, stride, max_cav = job
    out = {m: [] for m in METRICS}
    cavs = cav_order(scen_dir, max_cav)
    ego = cavs[0]
    ts = sorted(f[:-5] for f in os.listdir(os.path.join(scen_dir, ego))
                if f.endswith('.yaml') and 'additional' not in f)
    for t in ts[::stride]:
        poses = {}
        for c in cavs:
            y = os.path.join(scen_dir, c, t + '.yaml')
            if not os.path.exists(y):
                continue
            p = load_yaml_fast(y)
            poses[c] = p['lidar_pose']
            n = pcd_points(os.path.join(scen_dir, c, t + '.pcd'))
            if n is not None:
                out['points'].append(n)
            if c == ego:
                e = p['lidar_pose']
                out['ego_speed'].append(p['ego_speed'] * KMH)
                veh = p['vehicles']
                out['objects'].append(len(veh))
                for v in veh.values():
                    loc = v['location']
                    out['obj_dist'].append(math.hypot(loc[0] - e[0], loc[1] - e[1]))
                    out['speed'].append(v['speed'] * KMH)
        e = poses.get(ego)
        if e is not None:
            for c, q in poses.items():
                if c != ego:
                    out['peer_dist'].append(math.hypot(q[0] - e[0], q[1] - e[1]))
    return out


def collect(root, stride, workers, max_cav):
    scen = sorted(os.path.join(root, s) for s in os.listdir(root) if os.path.isdir(os.path.join(root, s)))
    agg = {m: [] for m in METRICS}
    with Pool(workers) as pool:
        for part in pool.imap_unordered(scene_stats, [(s, stride, max_cav) for s in scen]):
            for m in METRICS:
                agg[m] += part[m]
    return {m: np.asarray(v, dtype=np.float64) for m, v in agg.items()}, len(scen)


def ks(a, b):
    if len(a) == 0 or len(b) == 0:
        return math.nan
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True, help='name=dir')
    ap.add_argument('--sets', nargs='+', required=True, help='name=dir ...')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--stride', type=int, default=5, help='use every n-th timestamp')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max_cav', type=int, default=5)
    args = ap.parse_args()
    sets = [tuple(args.ref.split('=', 1))] + [tuple(s.split('=', 1)) for s in args.sets]
    data = {}
    for name, root in sets:
        data[name], n = collect(root, args.stride, args.workers, args.max_cav)
        print(f'{name}: {n} scenes, {len(data[name]["objects"])} frames')
    ref = sets[0][0]
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for name, _ in sets:
        for m in METRICS:
            x = data[name][m]
            q = np.percentile(x, [5, 25, 50, 75, 95]) if len(x) else [math.nan] * 5
            r5, r95 = np.percentile(data[ref][m], [5, 95]) if len(data[ref][m]) else (math.nan, math.nan)
            rows.append({'set': name, 'metric': m, 'n': len(x), 'mean': float(x.mean()) if len(x) else math.nan,
                         'p5': q[0], 'p25': q[1], 'p50': q[2], 'p75': q[3], 'p95': q[4],
                         'ks_vs_ref': ks(x, data[ref][m]) if name != ref else 0.0,
                         'median_in_ref_5_95': bool(r5 <= q[2] <= r95) if len(x) else False})
    with open(os.path.join(args.out_dir, 'env_stats.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, m in zip(axes.ravel(), METRICS):
        allx = np.concatenate([data[n][m] for n, _ in sets if len(data[n][m])])
        if len(allx) == 0:
            continue
        bins = np.linspace(np.percentile(allx, 0.5), np.percentile(allx, 99.5), 40)
        for name, _ in sets:
            if len(data[name][m]):
                ax.hist(data[name][m], bins=bins, density=True, histtype='step', linewidth=1.5, label=name)
        ax.set_title(m)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'env_hist.png'), dpi=110)
    for r in rows:
        if r['set'] != ref:
            print(f"{r['set']:>12} {r['metric']:>10} median {r['p50']:.1f} (ref range ok={r['median_in_ref_5_95']}) "
                  f"KS {r['ks_vs_ref']:.2f}")


if __name__ == '__main__':
    main()
