# -*- coding: utf-8 -*-
"""
Closed-loop log replay on generated scenes (plan Phase A; pre-registered in DECISIONS.md section 8).

G1 scored plans open-loop per frame: a plan that brakes never changed where the ego was one frame later. Here the
ego acts on its plans. From the first recorded frame (8 s before the conflict) it replans every frame with the
labeler's planner and moves to the plan's next state along its planned route. Every other actor replays
gt_actors.yaml and does not react to the ego.

What the ego knows at each frame comes from the logged visibility labels:
  ego_only   objects the ego's LiDAR sees
  full       objects any connected car in comm range sees, plus the peers' own states
  oracle     every present actor
Visibility uses the logged ego pose; the drift between simulated and logged ego positions is recorded.

Settings: primary (labeler planner unchanged), eb6 / eb8 (emergency brake at 6 / 8 m/s^2 at any ego speed).
Outcomes per (scene, setting, mode): at-fault collision (primary, nuPlan typing), any overlap, overlap from behind
(replay artefact), min TTC to the hazard, distance travelled, first braking frame, first frame the hazard is known.

Usage:
  python opencood/tools/idc_bench/closed_loop.py --data_dir ../data/idc_bench/pilot_s \
      --vis ../results/idc_bench/E3/visibility_pilot_s.pkl --out_dir ../results/idc_bench/A_closed_loop
"""

import argparse
import copy
import csv
import math
import os
import pickle
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import yaml

from opencood.tools.idc.geometry import HL, YAW, Path, obb_overlap, relative_angle
from opencood.tools.idc.label_idc import classify_object
from opencood.tools.idc.planner_pdm import Planner
from opencood.tools.idc.scene_builder import load_cfg
from opencood.tools.idc_bench.bench_scene import BenchScenario
from opencood.tools.idc_bench.label_bench import role_map
from opencood.tools.visrecall.analyze_visrecall import bootstrap, visible_set

MODES = ('ego_only', 'full', 'oracle')
SETTINGS = {
    'primary': {},
    'eb6': {'emergency_brake': {'decel': 6.0, 'max_ego_speed': math.inf}},
    'eb8': {'emergency_brake': {'decel': 8.0, 'max_ego_speed': math.inf}},
}
BRAKE_CMD = -1.0          # m/s^2: first frame with a planned acceleration below this counts as braking onset


def setting_cfg(cfg, name):
    c = copy.deepcopy(cfg)
    for k, v in SETTINGS[name].items():
        c[k] = dict(c[k], **v) if isinstance(v, dict) else v
    c['virtual_stop_lines'] = False
    return c


def known_mask(scene, vis_rec, cfg, mode):
    """Objects of scene['objects'] the ego knows in this mode."""
    ob = scene['objects']
    N = len(ob['ids'])
    if mode == 'oracle':
        return np.ones(N, dtype=bool)
    agents = scene['agents']
    ego, peers = agents[0], agents[1:]
    m = np.zeros(N, dtype=bool)
    for j, oid in enumerate(ob['ids']):
        rec = vis_rec['objects'].get(int(oid))
        vset = visible_set(rec['vis'], agents, cfg['vis_label'], cfg['vis_tau']) if rec else []
        _, e, s = classify_object(vset, ego)
        m[j] = e
        if mode == 'full':
            m[j] |= bool(s) or (cfg['cav_states_known'] and ob['is_cav'][j] and str(int(oid)) in peers)
    return m


class Replay:
    """One closed-loop run of one scene in one setting and mode."""

    def __init__(self, sd, cfg):
        self.sd = sd
        self.cfg = cfg
        self.planner = Planner(cfg)
        self.K = self.planner.n + max(cfg['planner_ttc_steps'])
        ei = sd.id_index[int(sd.cav_ids[0])]
        self.ei = ei
        self.half = sd.box[ei, 0, 3:5].copy()
        # route with a long straight extension, so the ego never runs off its end
        xy = sd.route_xy
        d = xy[-1] - xy[-2]
        ext = xy[-1] + 300.0 * d / np.linalg.norm(d)
        self.route = Path(np.vstack([xy, ext]))

    def ego_box(self, s):
        x, y, yaw, _ = self.route.interpolate(s)
        return np.array([float(x), float(y), float(yaw), *self.half])

    def scene_at(self, ti, s, v):
        """Labeler scene at frame ti with the simulated ego (state s along the route, speed v)."""
        sd = self.sd
        scene = sd.build_frame(ti, K=self.K)
        box = self.ego_box(s)
        path, extended, length = sd.reference_path_from(box[:2], v, box[HL])
        scene['ego'] = dict(scene['ego'], box=box, speed=float(v))
        scene['path'], scene['path_extended'], scene['path_logged_len'] = path, extended, math.inf
        scene['stop_s'] = None
        return scene

    def step(self, ti, s, v, vis_rec, mode):
        scene = self.scene_at(ti, s, v)
        mask = known_mask(scene, vis_rec, self.cfg, mode)
        prep = self.planner.prepare(scene)
        pl = self.planner.plan(prep, mask)
        return pl, scene, mask

    def run(self, vis, mode, hazard_id):
        sd, dt = self.sd, self.cfg['dt']
        T = len(sd.timestamps)
        s0, _ = self.route.project(sd.box[self.ei, 0, None, :2])
        s, v = float(s0[0]), float(max(sd.cav_speed[sd.cav_ids[0]][0], 0.0))
        S, V, A = [s], [v], []
        known_hazard, brake_ti, emerg = None, None, 0
        for ti in range(T - 1):
            pl, scene, mask = self.step(ti, s, v, vis[(sd.name, sd.timestamps[ti])], mode)
            a = (pl['v'][1] - pl['v'][0]) / dt
            if brake_ti is None and a < BRAKE_CMD:
                brake_ti = ti
            emerg += pl['emergency']
            if known_hazard is None:
                ids = scene['objects']['ids']
                j = np.where(ids == hazard_id)[0]
                if len(j) and mask[j[0]]:
                    known_hazard = ti
            s, v = s + float(pl['s'][1]), float(pl['v'][1])
            S.append(s)
            V.append(v)
            A.append(a)
        return self.outcome(np.array(S), np.array(V), hazard_id, known_hazard, brake_ti, emerg)

    def outcome(self, S, V, hazard_id, known_hazard, brake_ti, emerg):
        sd, cfg, P = self.sd, self.cfg, self.planner
        T = len(S)
        ego_b = np.stack([self.ego_box(s) for s in S])
        rows = np.array([i for i in range(len(sd.ids)) if i != self.ei])
        ob = sd.box[rows, :T].copy()
        val = sd.valid[rows, :T].copy()
        ov = np.zeros(ob.shape[:2] + (2,))
        ov[:, 1:] = np.diff(ob[..., :2], axis=1) / cfg['dt']
        ov[:, 1:][~(val[:, 1:] & val[:, :-1])] = 0.0
        first, af, ign = P._collisions(ego_b, V, ob, ov, val, 0.0)
        hit = obb_overlap(ego_b[None], ob) & val
        any_ti = np.where(hit.any(0))[0]
        behind = set()
        for i in np.where(hit.any(1))[0]:
            k = int(np.where(hit[i])[0][0])
            if relative_angle(ego_b[k, :2], ego_b[k, YAW], ob[i, k, :2]) > math.radians(cfg['agent_behind_deg']):
                behind.add(int(i))
        cap = int(round(cfg['ttc_cap_s'] / cfg['dt']))
        hz = np.where(sd.ids[rows] == hazard_id)[0]
        ttc_h = math.inf
        if len(hz):
            t = P._ttc(ego_b, V, ob[hz], val[hz], range(0, cap + 1), set())
            ttc_h = float(t[0])
        logged = sd.box[self.ei, :T, :2]
        drift = np.linalg.norm(ego_b[:, :2] - logged, axis=1)
        roles = role_map(sd.meta)
        ids = sd.ids[rows]
        t_conf = sd.conflict_count
        to_ttc = lambda ti: None if ti is None else sd.time_to_conflict(ti)
        return {
            'at_fault': bool(af), 'at_fault_roles': sorted({roles.get(int(ids[i]), 'other') for i in af}),
            'first_at_fault_ttc': to_ttc(int(first)) if math.isfinite(first) else None,
            'hazard_at_fault': any(int(ids[i]) == hazard_id for i in af),
            'any_overlap': bool(len(any_ti)), 'overlap_from_behind': bool(behind),
            'min_ttc_hazard': ttc_h, 'distance_m': float(S[-1] - S[0]), 'final_speed': float(V[-1]),
            'brake_onset_ttc': to_ttc(brake_ti), 'hazard_known_ttc': to_ttc(known_hazard),
            'emergency_frames': int(emerg), 'drift_max_m': float(drift.max()),
            'drift_share_gt2m': float((drift > 2.0).mean()), 'conflict_count': t_conf,
        }


def run_scene(job):
    scen_dir, vis, cfg, settings = job
    t = time.time()
    sd = BenchScenario(scen_dir, cfg)
    hazard = int(sd.meta['roles']['hazard'])
    out = []
    for name in settings:
        rep = Replay(sd, setting_cfg(cfg, name))
        for mode in MODES:
            r = rep.run(vis, mode, hazard)
            r.update({'scene': sd.name, 'type': sd.meta['type'], 'benign': bool(sd.meta['benign_twin']),
                      'setting': name, 'mode': mode})
            out.append(r)
    print(f'{sd.name}: {time.time() - t:.0f}s', flush=True)
    return out


def a2_rule(res, valid_scenes, rng, n_boot, groups=None):
    """Decision rule A2 on S2 hazard scenes: ego_only minus full at-fault crashes, paired bootstrap over scenes.
    groups: {name: scene types}; default the pre-registered S2 crossing, plus all S2 types pooled (DECISIONS 12)."""
    if groups is None:
        s2 = sorted({r['type'] for r in res if r['type'].startswith('s2_crossing')})
        groups = {'s2_crossing': ['s2_crossing'], 's2_pooled': s2}
    rows = []
    for (group, types), subset in [(g, s) for g in groups.items() for s in ('all', 'valid_only')]:
        for setting in SETTINGS:
            crash = defaultdict(dict)
            for r in res:
                if r['type'] not in types or r['benign'] or r['setting'] != setting:
                    continue
                if subset == 'valid_only' and r['scene'] not in valid_scenes:
                    continue
                crash[r['scene']][r['mode']] = int(r['at_fault'])
            scenes = sorted(crash)
            if not scenes:
                continue
            diff = lambda ss: float(sum(crash[s]['ego_only'] - crash[s]['full'] for s in ss))
            lo, hi = bootstrap(diff, scenes, n_boot, rng)
            d = diff(scenes)
            rows.append({'group': group, 'subset': subset, 'setting': setting, 'scenes': len(scenes),
                         'crash_ego_only': sum(crash[s]['ego_only'] for s in scenes),
                         'crash_full': sum(crash[s]['full'] for s in scenes),
                         'crash_oracle': sum(crash[s]['oracle'] for s in scenes),
                         'diff': d, 'diff_lo': lo, 'diff_hi': hi,
                         # pre-registered as >= 3 of 19 scenes; scaled to the group's size (DECISIONS 12)
                         'benefit_real': bool(d >= 3 * len(scenes) / 19 and lo > 0)})
    return rows


def summary(res):
    agg = defaultdict(lambda: defaultdict(list))
    for r in res:
        agg[(r['type'], 'benign' if r['benign'] else 'hazard', r['setting'], r['mode'])]['r'].append(r)
    rows = []
    for (ty, kind, setting, mode), d in sorted(agg.items()):
        rs = d['r']
        lead = [r['hazard_known_ttc'] - r['brake_onset_ttc'] for r in rs
                if r['hazard_known_ttc'] is not None and r['brake_onset_ttc'] is not None]
        rows.append({'type': ty, 'kind': kind, 'setting': setting, 'mode': mode, 'scenes': len(rs),
                     'at_fault': sum(r['at_fault'] for r in rs),
                     'hazard_at_fault': sum(r['hazard_at_fault'] for r in rs),
                     'any_overlap': sum(r['any_overlap'] for r in rs),
                     'overlap_from_behind': sum(r['overlap_from_behind'] for r in rs),
                     'hazard_known': sum(r['hazard_known_ttc'] is not None for r in rs),
                     'median_known_ttc': float(np.median([r['hazard_known_ttc'] for r in rs
                                                          if r['hazard_known_ttc'] is not None]))
                     if any(r['hazard_known_ttc'] is not None for r in rs) else math.nan,
                     'median_brake_delay_s': float(np.median(lead)) if lead else math.nan,
                     'median_distance_m': float(np.median([r['distance_m'] for r in rs])),
                     'stopped_at_end': sum(r['final_speed'] < 0.5 for r in rs),
                     'drift_gt2m_share': float(np.mean([r['drift_share_gt2m'] for r in rs]))})
    return rows


def write(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--vis', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--validation', default=None, help='validation.csv, for the valid-only A2 row')
    ap.add_argument('--settings', nargs='*', default=list(SETTINGS))
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--n_boot', type=int, default=1000)
    args = ap.parse_args()
    bench = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench_config.yaml')))
    cfg = load_cfg(None, bench.get('label_overrides', {}))
    with open(args.vis, 'rb') as f:
        vis = pickle.load(f)['frames']
    scen = args.scenes or sorted(s for s in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, s)))
    jobs = [(os.path.join(args.data_dir, s), {k: v for k, v in vis.items() if k[0] == s}, cfg, args.settings)
            for s in scen]
    res = []
    with Pool(args.workers) as pool:
        for part in pool.imap_unordered(run_scene, jobs):
            res.extend(part)
    res.sort(key=lambda r: (r['scene'], r['setting'], r['mode']))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'closed_loop.pkl'), 'wb') as f:
        pickle.dump({'cfg': cfg, 'settings': SETTINGS, 'results': res}, f)
    write([{k: (';'.join(v) if isinstance(v, list) else v) for k, v in r.items()} for r in res],
          os.path.join(args.out_dir, 'closed_loop_runs.csv'))
    summ = summary(res)
    write(summ, os.path.join(args.out_dir, 'closed_loop_summary.csv'))
    valid = {r['scene'] for r in res}
    if args.validation:
        with open(args.validation) as f:
            valid = {r['scene'] for r in csv.DictReader(f) if r['pass'] == 'True'}
    a2 = a2_rule(res, valid, np.random.default_rng(cfg['seed']), args.n_boot)
    write(a2, os.path.join(args.out_dir, 'a2_rule.csv'))
    for r in summ + a2:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
