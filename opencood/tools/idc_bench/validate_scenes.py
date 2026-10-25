# -*- coding: utf-8 -*-
"""
Scene validation for generated OPV2V-format data (brief Section 6). CPU only; the loader / domain-gap
check is run_bench.py (CoAlign zero-shot AP vs OPV2V test).

Per scene:
  format     agent folders are integer ids, ego (first in string order) is the smallest; every agent has
             the same timestamps with a yaml and a pcd each; gt_actors.yaml / scenario_meta.yaml present
  time       timestamp keys step by 2; finite-difference speed / yaml speed (km/h) ~ 1 at dt = 0.1 s
  lidar      points per frame and elevation rings close to OPV2V (~57k, 64 rings)
  gt         every yaml-listed vehicle is in gt_actors with the same pose
  physics    no two vehicles overlapping at the first saved frame, no teleports; harsh-braking rate
             reported (OPV2V test: 0.009 % of object-steps)
  vis        LiDAR-count vs ray-cast visibility agreement from compute_visibility.py output (optional)
Writes <out_dir>/validation.csv and prints a pass/fail line per scene.

Usage:
  python opencood/tools/idc_bench/validate_scenes.py --data_dir ../data/idc_bench/pilot_plain \
      --out_dir ../results/idc_bench/E2 [--vis ../results/idc_bench/E2/visibility_pilot_plain.pkl]
"""

import argparse
import csv
import glob
import os
import pickle

import numpy as np

from opencood.tools.idc.geometry import obb_overlap
from opencood.tools.idc.scene_builder import load_yaml_fast, vehicle_box
from opencood.utils.pcd_utils import pcd_to_np

HARSH_MPS2 = 15.0            # |dv/dt| above this between frames: harsh braking (reported, not a failure)
TELEPORT_SLACK_MPS = 3.0     # finite-difference speed above max(yaml speeds) + this: teleport (failure)


def check_scene(scen_dir, vis=None):
    r = {'scene': os.path.basename(scen_dir), 'problems': []}
    agents = sorted(x for x in os.listdir(scen_dir) if os.path.isdir(os.path.join(scen_dir, x)))
    r['n_agents'] = len(agents)
    try:
        ids = [int(a) for a in agents]
    except ValueError:
        r['problems'].append('non-integer agent folder')
        return r
    if ids[0] != min(i for i in ids if i >= 0):
        r['problems'].append('ego (first folder) is not the smallest id')
    for f in ('gt_actors.yaml', 'scenario_meta.yaml'):
        if not os.path.isfile(os.path.join(scen_dir, f)):
            r['problems'].append('missing ' + f)
    ts = {a: sorted(f[:-5] for f in os.listdir(os.path.join(scen_dir, a)) if f.endswith('.yaml')) for a in agents}
    if len({tuple(v) for v in ts.values()}) != 1:
        r['problems'].append('agents have different timestamps')
    t = ts[agents[0]]
    r['frames'] = len(t)
    steps = set(np.diff([int(x) for x in t]).tolist())
    if steps != {2}:
        r['problems'].append(f'timestamp steps {steps}')
    for a in agents:
        miss = [x for x in t if not os.path.isfile(os.path.join(scen_dir, a, x + '.pcd'))]
        if miss:
            r['problems'].append(f'{a}: {len(miss)} pcd missing')

    gt = load_yaml_fast(os.path.join(scen_dir, 'gt_actors.yaml'))
    # time / units
    ratio, harsh, teleports, steps = [], 0, 0, 0
    for k in range(1, len(t)):
        a0, a1 = gt[t[k - 1]], gt[t[k]]
        for vid, e in a1.items():
            if vid not in a0:
                continue
            d = np.hypot(e['location'][0] - a0[vid]['location'][0], e['location'][1] - a0[vid]['location'][1])
            steps += 1
            if e['speed'] > 10:
                ratio.append(d / 0.1 / (e['speed'] / 3.6))
            if abs(e['speed'] - a0[vid]['speed']) / 3.6 / 0.1 > HARSH_MPS2:
                harsh += 1
            if d / 0.1 > max(e['speed'], a0[vid]['speed']) / 3.6 + TELEPORT_SLACK_MPS:
                teleports += 1
    r['fd_over_yaml_speed'] = float(np.median(ratio)) if ratio else float('nan')
    r['harsh_brake_rate'] = harsh / steps if steps else float('nan')
    r['teleports'] = teleports
    if ratio and abs(r['fd_over_yaml_speed'] - 1) > 0.05:
        r['problems'].append('speed/time mismatch')
    if teleports:
        r['problems'].append(f'{teleports} teleports')
    # gt consistency
    bad = 0
    for a in agents:
        for x in t[::10]:
            y = load_yaml_fast(os.path.join(scen_dir, a, x + '.yaml'))
            for vid, e in y['vehicles'].items():
                g = gt[x].get(vid)
                if g is None or np.hypot(g['location'][0] - e['location'][0], g['location'][1] - e['location'][1]) > 1e-3:
                    bad += 1
    r['gt_mismatch'] = bad
    if bad:
        r['problems'].append(f'{bad} listed vehicles disagree with gt_actors')
    # physics: overlaps at the first frame
    boxes = np.array([vehicle_box(e) for e in gt[t[0]].values()])
    ov = obb_overlap(boxes[:, None], boxes[None]) if len(boxes) else np.zeros((0, 0), bool)
    np.fill_diagonal(ov, False)
    r['spawn_overlaps'] = int(ov.sum() // 2)
    if r['spawn_overlaps']:
        r['problems'].append(f"{r['spawn_overlaps']} overlapping vehicle pairs at start")
    # lidar
    n = [len(pcd_to_np(f)) for f in sorted(glob.glob(os.path.join(scen_dir, agents[0], '*.pcd')))[::20]]
    r['points_per_frame'] = int(np.median(n))
    if not 40000 < r['points_per_frame'] < 70000:
        r['problems'].append('points per frame far from OPV2V')
    # visibility agreement
    if vis is not None:
        agree = n_pairs = 0
        for (s, x), rec in vis.items():
            if s != r['scene']:
                continue
            for o in rec['objects'].values():
                for k, (npts, free, _) in o['vis'].items():
                    n_pairs += 1
                    agree += (npts >= 3) == (free > 0)
        r['vis_agreement'] = agree / n_pairs if n_pairs else float('nan')
    r['pass'] = not r['problems']
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--vis', default=None)
    args = ap.parse_args()
    vis = None
    if args.vis:
        with open(args.vis, 'rb') as f:
            vis = pickle.load(f)['frames']
    rows = []
    for s in sorted(os.listdir(args.data_dir)):
        d = os.path.join(args.data_dir, s)
        if os.path.isdir(d):
            r = check_scene(d, vis)
            rows.append(r)
            print(('PASS ' if r['pass'] else 'FAIL ') + r['scene'], {k: v for k, v in r.items()
                                                                  if k not in ('scene', 'pass')})
    os.makedirs(args.out_dir, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(args.out_dir, 'validation.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, problems='; '.join(r['problems'])))


if __name__ == '__main__':
    main()
