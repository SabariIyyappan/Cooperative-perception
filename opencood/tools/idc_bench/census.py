# -*- coding: utf-8 -*-
"""
E1 census (RQ0): how much decision-critical cooperative content does a dataset contain?

  label    run the v1 Level A labeler (idc.label_idc.FrameLabeler) on a dataset through its adapter and
           write labels_<tag>.pkl + objects/frames CSVs (same format as v1)
  summary  one census row per (dataset, subset) from any number of label pickles

DeepAccident: every vehicle agent is used as ego in turn (scenario key '<group>/<scenario>@<agent>'),
so the summary can report DeepAccident's default ego, the two colliding vehicles, and accident vs
normal (benign) scenarios separately. Frames need horizon_s of future, as in v1.

Usage:
  python opencood/tools/idc_bench/census.py label --dataset deepaccident \
      --root ../data/deepaccident/val --out_dir ../results/idc_bench/E1 --tag deepaccident_val
  python opencood/tools/idc_bench/census.py summary --out_dir ../results/idc_bench/E1 \
      --labels opv2v_test=../results/idc/phase1/labels_test.pkl deepaccident_val=../results/idc_bench/E1/labels_deepaccident_val.pkl
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import yaml

from opencood.tools.idc.analyze_idc import events
from opencood.tools.idc.label_idc import PLANNER_VERSION, FrameLabeler, git_commit, write_csvs
from opencood.tools.idc.scene_builder import load_cfg
from opencood.tools.idc_bench.adapters.deepaccident import VEHICLE_AGENTS, DeepAccidentScenario, \
    list_scenarios
from opencood.tools.visrecall.analyze_visrecall import bootstrap


def label_deepaccident(job):
    root, group, scen, cfg, max_frames = job
    out, dropped, info = {}, 0, {}
    t = time.time()
    lab = FrameLabeler(cfg)
    # DeepAccident clips end at the crash: frames closer to it than horizon_s can still be evaluated on the
    # steps that exist (min_future_s < horizon_s); v1's rule (full horizon required) is the default
    min_future = int(round(cfg.get('min_future_s', cfg['horizon_s']) / cfg['dt']))
    for ego in VEHICLE_AGENTS:
        try:
            sd = DeepAccidentScenario(root, group, scen, cfg, ego_agent=ego)
        except (FileNotFoundError, KeyError) as e:
            print(f'skip {group}/{scen}@{ego}: {e}', flush=True)
            continue
        info[sd.name] = {'group': group, 'kind': 'accident' if group.endswith('_accident') else 'normal',
                         'ego_agent': ego, 'colliding': ego in sd.meta['colliding'],
                         'obj_class': sd.obj_class}
        n = 0
        for ti in range(len(sd.timestamps)):
            if max_frames is not None and n >= max_frames:
                break
            if sd.n_future_steps(ti) < min_future:
                dropped += 1
                continue
            out[(sd.name, sd.timestamps[ti])] = lab.label(sd, ti, sd.visibility_record(ti))
            n += 1
    print(f'{group}/{scen}: {len(out)} frames in {time.time() - t:.0f}s', flush=True)
    return out, dropped, info


def cmd_label(args):
    overrides = {}
    for kv in args.override:
        k, v = kv.split('=', 1)
        overrides[k] = yaml.safe_load(v)
    cfg = load_cfg(args.config, overrides)
    if args.dataset != 'deepaccident':
        raise SystemExit('only the deepaccident adapter exists so far')
    scen = list_scenarios(args.root)
    if args.scenarios:
        scen = [s for s in scen if s[1] in args.scenarios]
    jobs = [(args.root, g, s, cfg, args.max_frames) for g, s in scen]
    frames, dropped, info = {}, 0, {}
    t = time.time()
    with Pool(args.workers) as pool:
        for part, d, inf in pool.imap_unordered(label_deepaccident, jobs):
            frames.update(part)
            dropped += d
            info.update(inf)
    meta = {'cfg': cfg, 'overrides': overrides, 'dataset': args.dataset, 'root': os.path.abspath(args.root),
            'cfg_hash': hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            'git_commit': git_commit(), 'planner_version': PLANNER_VERSION, 'scenarios': info,
            'n_frames': len(frames), 'dropped_short_future': dropped, 'runtime_s': time.time() - t}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'labels_{args.tag}.pkl'), 'wb') as f:
        pickle.dump({'meta': meta, 'frames': frames}, f)
    write_csvs(frames, args.out_dir, args.tag)
    n_idc = sum(r['idc'] for fr in frames.values() for r in fr['objects'])
    print(f'saved {len(frames)} frames ({dropped} dropped), {n_idc} IDC instances, {time.time() - t:.0f}s')


# ------------------------------------------------------------------ summary
def subsets(name, L):
    """(subset name, frame-key filter) pairs for one label file."""
    info = L['meta'].get('scenarios')
    if not info:
        return [('all', lambda k: True)]
    def f(pred):
        return lambda k: k[0] in info and pred(info[k[0]])
    return [('default ego, accident', f(lambda s: s['ego_agent'] == 'ego_vehicle' and s['kind'] == 'accident')),
            ('default ego, normal', f(lambda s: s['ego_agent'] == 'ego_vehicle' and s['kind'] == 'normal')),
            ('colliding vehicles as ego', f(lambda s: s['colliding'] and s['kind'] == 'accident')),
            ('all vehicles as ego, accident', f(lambda s: s['kind'] == 'accident')),
            ('all vehicles as ego, normal', f(lambda s: s['kind'] == 'normal'))]


def cluster_of(key):
    """Bootstrap cluster: the scenario (all egos of one DeepAccident scenario together)."""
    return key[0].split('@')[0]


VRU = {'pedestrian', 'cyclist', 'bicycle', 'motorcycle'}


def census_row(frames, cfg, rng, n_boot, info=None):
    excl = cfg.get('exclude_agent_bodies', False)
    cls_of = lambda k, oid: (info or {}).get(k[0], {}).get('obj_class', {}).get(oid, 'car')
    per = defaultdict(lambda: defaultdict(float))
    dists, idc = [], set()
    for k, fr in frames.items():
        c = per[cluster_of(k)]
        c['frames'] += 1
        c['failed'] += fr['failed']
        c['full_af'] += fr['full']['at_fault']
        c['ego_af'] += fr['ego_only']['at_fault']
        c['full_cost'] += fr['full']['cost']
        c['ego_cost'] += fr['ego_only']['cost']
        c['value_pos'] += fr['value_coop'] > 1e-9
        for r in fr['objects']:
            if r['is_cav'] and excl:
                continue
            if r['cls'] == 'sole_source':
                c['sole'] += 1
                dists.append(r['dist'])
                c['sole_near'] += r['dist'] < 30
                c['sole_changing'] += r['plan_changing']
            c['idc'] += r['idc']
            if r['idc']:
                c['idc_vru' if cls_of(k, r['id']) in VRU else 'idc_vehicle'] += 1
            c['redundant'] += r['redundant_critical']
            if r['idc']:
                idc.add((k[0], k[1], r['id']))
    cl = sorted(per)
    tot = lambda key, s=cl: sum(per[x][key] for x in s)
    rate = lambda a, b: (lambda s: tot(a, s) / tot(b, s) if tot(b, s) else float('nan'))
    diff = lambda s: rate('ego_af', 'frames')(s) - rate('full_af', 'frames')(s)
    lo, hi = bootstrap(diff, cl, n_boot, rng)
    q = np.percentile(dists, [10, 50, 90]) if dists else [np.nan] * 3
    n_sole = tot('sole')
    return {
        'scenarios': len(cl), 'frames': int(tot('frames')), 'failed_frames': int(tot('failed')),
        'sole_source': int(n_sole), 'sole_dist_q10': q[0], 'sole_dist_median': q[1], 'sole_dist_q90': q[2],
        'sole_within_30m': int(tot('sole_near')), 'sole_plan_changing': int(tot('sole_changing')),
        'idc': int(tot('idc')), 'idc_vehicle': int(tot('idc_vehicle')), 'idc_vru': int(tot('idc_vru')),
        'idc_events': events(idc), 'idc_share_of_sole': tot('idc') / n_sole if n_sole else np.nan,
        'frames_with_idc': len({(a, b) for a, b, _ in idc}), 'redundant_critical': int(tot('redundant')),
        'full_at_fault_rate': rate('full_af', 'frames')(cl), 'ego_only_at_fault_rate': rate('ego_af', 'frames')(cl),
        'coop_at_fault_reduction': diff(cl), 'coop_reduction_ci_lo': lo, 'coop_reduction_ci_hi': hi,
        'mean_full_cost': rate('full_cost', 'frames')(cl), 'mean_ego_only_cost': rate('ego_cost', 'frames')(cl),
        'frames_coop_lowers_cost': rate('value_pos', 'frames')(cl),
    }


def cmd_summary(args):
    rows = []
    for kv in args.labels:
        name, path = kv.split('=', 1)
        with open(path, 'rb') as f:
            L = pickle.load(f)
        cfg = dict(L['meta']['cfg'])
        cfg.setdefault('exclude_agent_bodies', True)
        rng = np.random.default_rng(cfg['seed'])
        for sub, keep in subsets(name, L):
            frames = {k: v for k, v in L['frames'].items() if keep(k)}
            if not frames:
                continue
            rows.append(dict({'dataset': name, 'subset': sub},
                             **census_row(frames, cfg, rng, args.n_boot, L['meta'].get('scenarios'))))
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, 'census.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:18s} {r['subset']:30s} frames={r['frames']:5d} sole={r['sole_source']:5d} "
              f"med={r['sole_dist_median']:.0f}m <30m={r['sole_within_30m']:4d} idc={r['idc']:4d} "
              f"veh/vru={r['idc_vehicle']}/{r['idc_vru']} ev={r['idc_events']:3d} full_af={r['full_at_fault_rate']:.3f} ego_af={r['ego_only_at_fault_rate']:.3f} "
              f"red={r['coop_at_fault_reduction']:+.3f} [{r['coop_reduction_ci_lo']:+.3f},{r['coop_reduction_ci_hi']:+.3f}]")
    print('->', path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('label')
    a.add_argument('--dataset', required=True, choices=['deepaccident'])
    a.add_argument('--root', required=True)
    a.add_argument('--out_dir', required=True)
    a.add_argument('--tag', required=True)
    a.add_argument('--config', default=None)
    a.add_argument('--override', nargs='*', default=[])
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--scenarios', nargs='*', default=None)
    a.add_argument('--max_frames', type=int, default=None)
    b = sub.add_parser('summary')
    b.add_argument('--labels', nargs='+', required=True, help='name=path')
    b.add_argument('--out_dir', required=True)
    b.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args()
    cmd_label(args) if args.cmd == 'label' else cmd_summary(args)


if __name__ == '__main__':
    main()
