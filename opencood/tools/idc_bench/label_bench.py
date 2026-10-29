# -*- coding: utf-8 -*-
"""
Level A labels for generated scenes (brief Section 5): the v1 labeler (idc.label_idc.FrameLabeler) on
BenchScenario (gt_actors tracks, planned ego route), with visibility from compute_visibility.py.

Each frame record gets the scene's type, whether it is a benign twin, its time to conflict, and the role
of every object (hazard, occluder, peer, background), so the gate can ask whether IDC objects are the
staged hazards or something else.

Usage:
  python opencood/tools/visrecall/compute_visibility.py --data_dir ../data/idc_bench/pilot_s \
      --out ../results/idc_bench/E3/visibility_pilot_s.pkl
  python opencood/tools/idc_bench/label_bench.py --data_dir ../data/idc_bench/pilot_s \
      --vis ../results/idc_bench/E3/visibility_pilot_s.pkl --out_dir ../results/idc_bench/E3 --tag pilot_s
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from multiprocessing import Pool

import yaml

from opencood.tools.idc.label_idc import PLANNER_VERSION, FrameLabeler, git_commit, write_csvs
from opencood.tools.idc.scene_builder import load_cfg
from opencood.tools.idc_bench.bench_scene import BenchScenario


def role_map(meta):
    r = meta['roles']
    out = {int(r['ego']): 'ego', int(r['hazard']): 'hazard'}
    if r.get('occluder') is not None:
        out[int(r['occluder'])] = 'occluder'
    for p in r['peers']:
        out[int(p['id'])] = 'peer_' + p['mode']
    for b in r.get('background', []):
        out[int(b)] = 'background'
    return out


def label_scene(job):
    scen_dir, vis, cfg = job
    t = time.time()
    sd = BenchScenario(scen_dir, cfg)
    lab = FrameLabeler(cfg)
    roles = role_map(sd.meta)
    out, dropped = {}, 0
    for ti in range(len(sd.timestamps)):
        if sd.n_future_steps(ti) < lab.H:
            dropped += 1
            continue
        key = (sd.name, sd.timestamps[ti])
        rec = lab.label(sd, ti, vis[key])
        rec['scene_type'] = sd.meta['type']
        rec['benign'] = bool(sd.meta['benign_twin'])
        rec['time_to_conflict'] = sd.time_to_conflict(ti)
        for r in rec['objects']:
            r['role'] = roles.get(r['id'], 'other')
        out[key] = rec
    print(f'{sd.name}: {len(out)} frames in {time.time() - t:.0f}s', flush=True)
    return out, dropped, {sd.name: {'type': sd.meta['type'], 'benign': bool(sd.meta['benign_twin']),
                                    'town': sd.meta['town'], 'params': sd.meta['params'],
                                    'roles': sd.meta['roles']}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--vis', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default=None)
    ap.add_argument('--override', nargs='*', default=[])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    overrides = {}
    for kv in args.override:
        k, v = kv.split('=', 1)
        overrides[k] = yaml.safe_load(v)
    bench = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench_config.yaml')))
    cfg = load_cfg(args.config, dict(bench.get('label_overrides', {}), **overrides))
    with open(args.vis, 'rb') as f:
        vis = pickle.load(f)['frames']
    scen = sorted(s for s in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, s)))
    jobs = [(os.path.join(args.data_dir, s), {k: v for k, v in vis.items() if k[0] == s}, cfg) for s in scen]
    frames, dropped, info = {}, 0, {}
    t = time.time()
    with Pool(args.workers) as pool:
        for part, d, inf in pool.imap_unordered(label_scene, jobs):
            frames.update(part)
            dropped += d
            info.update(inf)
    meta = {'cfg': cfg, 'overrides': overrides, 'data_dir': os.path.abspath(args.data_dir),
            'cfg_hash': hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            'git_commit': git_commit(), 'planner_version': PLANNER_VERSION, 'scenes': info,
            'n_frames': len(frames), 'dropped_short_future': dropped, 'runtime_s': time.time() - t}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'labels_{args.tag}.pkl'), 'wb') as f:
        pickle.dump({'meta': meta, 'frames': frames}, f)
    write_csvs(frames, args.out_dir, args.tag)
    n_idc = sum(r['idc'] for fr in frames.values() for r in fr['objects'])
    print(f'saved {len(frames)} frames ({dropped} dropped), {n_idc} IDC instances -> {args.out_dir}')


if __name__ == '__main__':
    main()
