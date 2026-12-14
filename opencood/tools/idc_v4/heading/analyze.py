# -*- coding: utf-8 -*-
"""
Score the peer-yaw sweep (brief v4 §6.2). For each single-peer target car and each θ, take the highest-scoring
prediction (score ≥ 0.2) whose centre is within 2 m.

Measured per target and θ:
- `hit`: whether such a prediction exists.
- `folded` heading error, 0–90° (long axis).
- `signed` heading error, 0–180° (front direction from the corner order). It catches 180° flips.
- `phi`: the witness's yaw relative to the ego after the turn, folded to 0–90°.
- `phi_signed`: the same, 0–180°.

Output: a CSV of all rows, and printed tables of the median error by θ and by φ bin, per model and dataset.

Usage, from `CoAlign/`:
  python opencood/tools/idc_v4/heading/analyze.py --sweeps ../results/idc_v4/GA/sweep/*.pkl \
      --out ../results/idc_v4/GA/sweep_rows.csv
"""
import argparse
import csv
import os
import pickle
from collections import defaultdict

import numpy as np

SCORE = 0.2
RADIUS = 2.0


def fold90(d):
    d = abs(d) % 180.0
    return min(d, 180.0 - d)


def fold180(d):
    d = abs(d) % 360.0
    return min(d, 360.0 - d)


def front_yaw(c):
    """Box front direction (deg) from (8, 3) corners in OpenCOOD's template order (0, 1 front; 2, 3 rear)."""
    b = np.asarray(c)[:4, :2]
    v = b[:2].mean(0) - b[2:4].mean(0)
    return float(np.degrees(np.arctan2(v[1], v[0])))


def poses_of(frames_pickle_dump):
    """(scene, ts) -> {cav: yaw} from a CoAlign dump (ego is the first cav)."""
    with open(frames_pickle_dump, 'rb') as f:
        frames = pickle.load(f)['frames']
    out = {}
    for fr in frames:
        d = {str(c): float(p[4]) for c, p in zip(fr['cav_id_list'], fr['lidar_pose'])}
        d['__ego__'] = str(fr['cav_id_list'][0])
        out[tuple(fr['key'])] = d
    return out


def rows_for(sweep_path, dumps):
    with open(sweep_path, 'rb') as f:
        sw = pickle.load(f)
    with open(sw['frames'], 'rb') as f:
        fr = pickle.load(f)
    src = fr['source']
    poses = dumps[src]
    model = os.path.basename(sweep_path).split('_')[0]
    rows = []
    for s, t, wit, tgts in fr['items']:
        key = (s, t)
        if key not in poses:
            continue
        p = poses[key]
        rel = p[str(wit)] - p[p['__ego__']]
        for theta, preds in sw['preds'].items():
            if key not in preds:
                continue
            corners, score = preds[key]
            keep = score >= SCORE
            corners, score = corners[keep], score[keep]
            ctr = corners[:, :4, :2].mean(1) if len(corners) else np.zeros((0, 2))
            phi = rel + theta
            for g in tgts:
                gc = fr['gt'][key][g]
                gctr = np.asarray(gc)[:4, :2].mean(0)
                d = np.linalg.norm(ctr - gctr, axis=1) if len(ctr) else np.zeros(0)
                ok = np.where(d <= RADIUS)[0]
                row = {'model': model, 'source': src, 'scene': s, 'ts': t, 'id': g, 'theta': theta,
                       'phi': fold90(phi), 'phi_signed': fold180(phi), 'hit': int(len(ok) > 0),
                       'folded': np.nan, 'signed': np.nan, 'centre_err': np.nan, 'score': np.nan}
                if len(ok):
                    k = ok[np.argmax(score[ok])]
                    e = front_yaw(corners[k]) - front_yaw(gc)
                    row.update(folded=fold90(e), signed=fold180(e), centre_err=float(d[k]), score=float(score[k]))
                rows.append(row)
    return rows


def table(rows, key, bins=None):
    g = defaultdict(list)
    for r in rows:
        v = r[key]
        if bins is not None:
            v = next((f'{lo:.0f}-{hi:.0f}' for lo, hi in bins if lo <= v < hi), None)
        g[(r['model'], r['source'], v)].append(r)
    out = []
    for (m, s, v), rs in sorted(g.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]).zfill(8))):
        hits = [r for r in rs if r['hit']]
        fo = np.array([r['folded'] for r in hits])
        si = np.array([r['signed'] for r in hits])
        out.append((m, s, v, len(rs), len(hits) / max(len(rs), 1),
                    np.median(fo) if len(fo) else np.nan, np.mean(fo > 45) if len(fo) else np.nan,
                    np.median(si) if len(si) else np.nan, np.mean(si > 135) if len(si) else np.nan))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweeps', nargs='+', required=True)
    ap.add_argument('--opv2v_dump', default='../results/visrecall/fusion_noBA/noise_0/frames.pkl')
    ap.add_argument('--v3_dump', default='../results/idc_v3/P3/dumps/fusion_noBA/noise_0/frames.pkl')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    dumps = {'opv2v': poses_of(args.opv2v_dump), 'v3': poses_of(args.v3_dump)}
    rows = [r for p in args.sweeps for r in rows_for(p, dumps)]
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hdr = f"{'model':8s} {'data':6s} {'bin':>8s} {'n':>5s} {'hit':>5s} {'medFold':>7s} {'>45':>5s} {'medSign':>7s} {'>135':>5s}"
    for name, key, bins in (('by theta', 'theta', None),
                            ('by phi (folded relative yaw after turn)', 'phi',
                             [(0, 15), (15, 35), (35, 55), (55, 75), (75, 90.01)])):
        print(f'\n== {name}\n{hdr}')
        for m, s, v, n, h, mf, f45, ms, s135 in table(rows, key, bins):
            vs = f'{v:.0f}' if isinstance(v, float) else str(v)
            print(f'{m:8s} {s:6s} {vs:>8s} {n:5d} {h:5.2f} {mf:7.1f} {f45:5.2f} {ms:7.1f} {s135:5.2f}')
    print(f'\nrows -> {args.out}')


if __name__ == '__main__':
    main()
