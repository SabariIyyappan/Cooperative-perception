# -*- coding: utf-8 -*-
"""
IDC stages 3 and 5: object classes, Level A (oracle perception) counterfactual
labels, Cooperative Necessity Score and source Shapley values.

Per frame (ego = first CAV, agents = CAVs within comm_range, as the dataset):
  E(o)  ego sees o (>= tau own-LiDAR points, or ray-cast label)
  S(o)  peers that see o
  class ego_visible | unavailable | sole_source | multi_source
  known(C) = {o : E(o) or S(o) & C}  (+ peer CAV k's own body if k in C and
             cav_states_known)
Plans (planner_pdm) are made for: full scene (C = all peers), ego-only (C = {}),
full minus each shared or ego-visible object, and every coalition of peers
(exact Shapley, <= 4 peers). Every plan is evaluated on ground-truth futures.

  plan_changing(o)   decision class differs or mean L2 > traj_change_l2_m
  safety_critical(o) plan without o has an at-fault collision with o or min TTC
                     with o < ttc_threshold_s, while the full plan has neither
  IDC                sole_source & safety_critical & not is_cav & frame not failed
  CNS(o)             GT cost(without o) - GT cost(full); cost = 1 - PDM score on GT
  failed frame       full-scene plan has an at-fault collision on GT

Output in --out_dir:
  labels_<split><suffix>.pkl   {'meta', 'frames': {(scenario, ts): record}}
  objects_<split><suffix>.csv  one row per (frame, object)
  frames_<split><suffix>.csv   one row per frame

Usage:
  python opencood/tools/idc/label_idc.py --data_dir dataset/OPV2V/test \
      --vis ../results/visrecall/visibility_opv2v_test.pkl --out_dir ../results/idc/phase1 --split test
  # sweep: --override horizon_s=2.0 --suffix _h2
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pickle
import subprocess
import time
from multiprocessing import Pool

import numpy as np
import yaml

from opencood.tools.idc.heuristics import HEURISTICS, heuristic_scores
from opencood.tools.idc.planner_pdm import Planner, gt_observation
from opencood.tools.idc.scene_builder import ScenarioData, cav_order, load_cfg
from opencood.tools.visrecall.analyze_visrecall import visible_set

PLANNER_VERSION = 'pdm-closed-reimpl-v1'


def classify_object(vset, ego):
    peers = tuple(k for k in vset if k != ego)
    if ego in vset:
        return 'ego_visible', True, peers
    if len(peers) == 0:
        return 'unavailable', False, peers
    return ('sole_source' if len(peers) == 1 else 'multi_source'), False, peers


def shapley(values, peers):
    """values: {frozenset(C): v(C)} for every C subset of peers -> {peer: phi}."""
    n = len(peers)
    phi = {}
    for k in peers:
        others = [p for p in peers if p != k]
        tot = 0.0
        for r in range(len(others) + 1):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for C in itertools.combinations(others, r):
                C = frozenset(C)
                tot += w * (values[C | {k}] - values[C])
        phi[k] = tot
    return phi


class FrameLabeler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.planner = Planner(cfg)
        self.H = int(round(cfg['horizon_s'] / cfg['dt']))
        cap = int(round(cfg['ttc_cap_s'] / cfg['dt']))
        self.K = max(self.H + cap, self.planner.n + max(cfg['planner_ttc_steps']))

    def label(self, sd, ti, vis_rec):
        return self.label_scene(sd.build_frame(ti, K=self.K), vis_rec)

    def label_scene(self, scene, vis_rec):
        cfg = self.cfg
        agents = scene['agents']
        ego = agents[0]
        peers = agents[1:]
        ob = scene['objects']
        N = len(ob['ids'])
        objs = vis_rec['objects']

        cls, E, S = [], np.zeros(N, dtype=bool), []
        for j, oid in enumerate(ob['ids']):
            rec = objs.get(int(oid))
            vset = visible_set(rec['vis'], agents, cfg['vis_label'], cfg['vis_tau']) if rec else []
            c, e, s = classify_object(vset, ego)
            cls.append(c)
            E[j] = e
            S.append(s)
        cav_owner = [str(int(o)) if (cfg['cav_states_known'] and ob['is_cav'][j] and str(int(o)) in peers)
                     else None for j, o in enumerate(ob['ids'])]

        def known(C):
            m = E.copy()
            for j in range(N):
                if any(k in C for k in S[j]) or (cav_owner[j] is not None and cav_owner[j] in C):
                    m[j] = True
            return m

        prep = self.planner.prepare(scene)
        gt_obs = gt_observation(scene)
        cache = {}

        def run(mask):
            key = mask.tobytes()
            if key not in cache:
                pl = self.planner.plan(prep, mask)
                ev = self.planner.evaluate_gt(prep, pl, gt_obs, self.H)
                cache[key] = (pl, ev)
            return cache[key]

        full_mask = known(set(peers))
        full_pl, full_ev = run(full_mask)
        ego_pl, ego_ev = run(known(set()))

        # coalitions and Shapley over peers
        values = {}
        for r in range(len(peers) + 1):
            for C in itertools.combinations(peers, r):
                values[frozenset(C)] = -run(known(set(C)))[1]['cost']
        phi = shapley(values, peers) if peers else {}

        thr = cfg['ttc_threshold_s']
        failed = full_ev['at_fault']
        heur = heuristic_scores(scene)
        rows = []
        for j, oid in enumerate(ob['ids']):
            oid = int(oid)
            r = {'id': oid, 'cls': cls[j], 'E': bool(E[j]), 'S': S[j], 'is_cav': bool(ob['is_cav'][j]),
                 'known_full': bool(full_mask[j]), 'vel_src': str(ob['vel_src'][j]),
                 'dist': float(np.linalg.norm(ob['box0'][j, :2] - scene['ego']['box'][:2])),
                 'ttc_full': full_ev['min_ttc'].get(oid, math.inf),
                 'coll_full': oid in full_ev['at_fault_ids'],
                 'ttc_ego_only': ego_ev['min_ttc'].get(oid, math.inf),
                 'coll_ego_only': oid in ego_ev['at_fault_ids']}
            for h in HEURISTICS:
                r['h_' + h] = float(heur[h][j])
            if full_mask[j] and cav_owner[j] is None:      # a peer CAV's own state stays known via V2X
                m = full_mask.copy()
                m[j] = False
                pl, ev = run(m)
                ade = float(np.linalg.norm(pl['box'][:self.H + 1, :2] - full_pl['box'][:self.H + 1, :2],
                                           axis=1).mean())
                r.update({
                    'removed': True, 'decision_wo': pl['decision'], 'ade': ade,
                    'decision_flip': pl['decision'] != full_pl['decision'],
                    'plan_changing': pl['decision'] != full_pl['decision'] or ade > cfg['traj_change_l2_m'],
                    'ttc_wo': ev['min_ttc'].get(oid, math.inf),
                    'coll_wo': oid in ev['at_fault_ids'],
                    'any_coll_wo': ev['at_fault'],
                    'cns': ev['cost'] - full_ev['cost'],
                })
                bad_wo = r['coll_wo'] or r['ttc_wo'] < thr
                bad_full = r['coll_full'] or r['ttc_full'] < thr
                r['safety_critical'] = bool(bad_wo and not bad_full)
            else:
                r.update({'removed': False, 'decision_wo': full_pl['decision'], 'ade': 0.0,
                          'decision_flip': False, 'plan_changing': False,
                          'ttc_wo': r['ttc_full'], 'coll_wo': r['coll_full'],
                          'any_coll_wo': full_ev['at_fault'], 'cns': 0.0, 'safety_critical': False})
            cand = not r['is_cav'] or not cfg['cav_states_known']
            r['idc'] = bool(cls[j] == 'sole_source' and r['safety_critical'] and cand and not failed)
            r['redundant_critical'] = bool(cls[j] == 'multi_source' and r['safety_critical'] and cand
                                           and not failed)
            r['coop_irrelevant'] = bool(cls[j] in ('sole_source', 'multi_source') and not r['plan_changing'])
            rows.append(r)

        return {
            'key': scene['key'], 'agents': agents, 'n_peers': len(peers),
            'ego_speed': scene['ego']['speed'], 'speed_limit': scene['speed_limit'],
            'stop_line': scene['stop_s'] is not None, 'path_extended': scene['path_extended'],
            'full': {'decision': full_pl['decision'], 'emergency': full_pl['emergency'],
                     'beyond_logged_path': full_pl['beyond_logged_path'],
                     'at_fault': full_ev['at_fault'], 'at_fault_ids': sorted(full_ev['at_fault_ids']),
                     'cost': full_ev['cost']},
            'ego_only': {'decision': ego_pl['decision'], 'emergency': ego_pl['emergency'],
                         'at_fault': ego_ev['at_fault'], 'at_fault_ids': sorted(ego_ev['at_fault_ids']),
                         'cost': ego_ev['cost']},
            'failed': bool(failed),
            'value_coop': ego_ev['cost'] - full_ev['cost'],
            'coalition_cost': {tuple(sorted(C)): -v for C, v in values.items()},
            'shapley': phi,
            'n_plans': len(cache),
            'objects': rows,
        }


def label_scenario(job):
    scenario_dir, vis_frames, cfg, max_frames = job[:4]
    ego_index = job[4] if len(job) > 4 else 0
    sd = ScenarioData(scenario_dir, cfg, ego_index)
    base = os.path.basename(scenario_dir.rstrip('/'))
    lab = FrameLabeler(cfg)
    out, dropped = {}, 0
    t = time.time()
    for ti in range(len(sd.timestamps)):
        if max_frames is not None and len(out) >= max_frames:
            break
        if sd.n_future_steps(ti) < lab.H:
            dropped += 1
            continue
        key = (sd.name, sd.timestamps[ti])
        out[key] = lab.label(sd, ti, vis_frames[(base, sd.timestamps[ti])])
    print(f'{sd.name}: {len(out)} frames ({dropped} without {cfg["horizon_s"]} s future) '
          f'in {time.time() - t:.0f}s', flush=True)
    return out, dropped


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(__file__),
                                       text=True).strip()
    except Exception:
        return 'unknown'


OBJ_FIELDS = ['scenario', 'timestamp', 'n_peers', 'failed', 'id', 'cls', 'E', 'n_src', 'S', 'is_cav',
              'known_full', 'vel_src', 'dist', 'removed', 'decision_wo', 'decision_flip', 'ade',
              'plan_changing', 'ttc_full', 'coll_full', 'ttc_wo', 'coll_wo', 'any_coll_wo',
              'ttc_ego_only', 'coll_ego_only', 'cns', 'safety_critical', 'idc', 'redundant_critical',
              'coop_irrelevant'] + ['h_' + h for h in HEURISTICS]
FRAME_FIELDS = ['scenario', 'timestamp', 'n_agents', 'n_peers', 'ego_speed', 'stop_line', 'path_extended',
                'full_decision', 'full_emergency', 'full_beyond_logged_path', 'full_at_fault', 'full_cost',
                'ego_decision', 'ego_at_fault', 'ego_cost', 'failed', 'value_coop', 'n_plans', 'shapley']


def write_csvs(frames, out_dir, tag):
    with open(os.path.join(out_dir, f'objects_{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=OBJ_FIELDS, extrasaction='ignore')
        w.writeheader()
        for key, fr in sorted(frames.items()):
            for r in fr['objects']:
                row = dict(r, scenario=key[0], timestamp=key[1], n_peers=fr['n_peers'],
                           failed=fr['failed'], n_src=len(r['S']), S='|'.join(r['S']))
                w.writerow(row)
    with open(os.path.join(out_dir, f'frames_{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
        w.writeheader()
        for key, fr in sorted(frames.items()):
            w.writerow({'scenario': key[0], 'timestamp': key[1], 'n_agents': len(fr['agents']),
                        'n_peers': fr['n_peers'], 'ego_speed': fr['ego_speed'],
                        'stop_line': fr['stop_line'], 'path_extended': fr['path_extended'],
                        'full_decision': fr['full']['decision'], 'full_emergency': fr['full']['emergency'],
                        'full_beyond_logged_path': fr['full']['beyond_logged_path'],
                        'full_at_fault': fr['full']['at_fault'], 'full_cost': fr['full']['cost'],
                        'ego_decision': fr['ego_only']['decision'], 'ego_at_fault': fr['ego_only']['at_fault'],
                        'ego_cost': fr['ego_only']['cost'], 'failed': fr['failed'],
                        'value_coop': fr['value_coop'], 'n_plans': fr['n_plans'],
                        'shapley': json.dumps(fr['shapley'])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--vis', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--config', default=None)
    ap.add_argument('--override', nargs='*', default=[], help='key=value (yaml value)')
    ap.add_argument('--suffix', default='')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--scenarios', nargs='*', default=None)
    ap.add_argument('--max_frames', type=int, default=None, help='smoke tests: frames per scenario')
    ap.add_argument('--all_egos', action='store_true',
                    help='label-statistics multiplier: each CAV in turn as ego (scenario keys get @<ego>)')
    args = ap.parse_args()

    overrides = {}
    for kv in args.override:
        k, v = kv.split('=', 1)
        overrides[k] = yaml.safe_load(v)
    cfg = load_cfg(args.config, overrides)
    with open(args.vis, 'rb') as f:
        vis = pickle.load(f)['frames']

    scen = sorted(x for x in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, x)))
    if args.scenarios:
        scen = [s for s in scen if s in args.scenarios]
    jobs = []
    for s in scen:
        n_cav = len(cav_order(os.path.join(args.data_dir, s), cfg['max_cav'])) if args.all_egos else 1
        for e in range(n_cav):
            jobs.append((os.path.join(args.data_dir, s), {k: v for k, v in vis.items() if k[0] == s}, cfg,
                         args.max_frames, e))
    frames, dropped = {}, 0
    t = time.time()
    with Pool(args.workers) as pool:
        for part, d in pool.imap_unordered(label_scenario, jobs):
            frames.update(part)
            dropped += d

    tag = args.split + args.suffix
    meta = {'cfg': cfg, 'overrides': overrides, 'all_egos': args.all_egos,
            'cfg_hash': hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            'git_commit': git_commit(), 'planner_version': PLANNER_VERSION,
            'data_dir': os.path.abspath(args.data_dir), 'vis': os.path.abspath(args.vis),
            'n_frames': len(frames), 'dropped_short_future': dropped,
            'runtime_s': time.time() - t}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'labels_{tag}.pkl'), 'wb') as f:
        pickle.dump({'meta': meta, 'frames': frames}, f)
    write_csvs(frames, args.out_dir, tag)
    n_idc = sum(r['idc'] for fr in frames.values() for r in fr['objects'])
    print(f'saved {len(frames)} frames ({dropped} dropped), {n_idc} IDC instances, '
          f'{time.time() - t:.0f}s -> {args.out_dir}/labels_{tag}.pkl')


if __name__ == '__main__':
    main()
