# -*- coding: utf-8 -*-
"""
Planner-free IDC labels (brief §2), computed offline from logged tracks for every frame.

An object o is IDC at frame t when
  1. hidden from the ego:  fewer than vis_tau of the ego's own LiDAR points fall in o's box;
  2. sole source:          exactly one other connected car within comm_range has >= vis_tau points on o;
  3. interacts with the ego within T_s (see `interaction`), decided from the logged futures of ego and o.
Connected cars are never IDC (exclude_cavs).

`interaction` (pure function, unit-tested):
  path conflict (ray filter)  o's footprint over [t, t+route_horizon] overlaps the ego's footprint over the same
                              future somewhere (the two swept paths share space). Otherwise: no interaction.
  follower rule               o behind the ego, within follower_lat_m laterally (same lane) and travelling in the
                              same direction at t never interacts
                              (a follower is not the ego's decision).
  footprint approach          min over [t, t+T] of the footprint distance at equal times <= d_m.
  PET                         over footprint-overlapping pairs (ego at time i, o at time j):
                              |i-j|*dt <= pet_s and both i, j <= T_s, excluding same-direction pairs where o
                              arrives after the ego (car following) or o was already on the ego's route at t
                              (lead traffic: only the approach test applies).
  interacts = path_conflict and (approach or PET)
  t_int     = time from t to the interaction (ego arrival at the best PET pair, or time of closest approach);
              shorter means more critical (continuous criticality for the training weights).

Conditions per object-frame (scene-level C5 is a design label, set by the generator):
  C1 hidden, 1 peer, interacts      (IDC)          C2 hidden, >= 2 peers, interacts
  C3 ego sees, interacts                           C4 hidden, 1 peer, no interaction
  C0 hidden, no peer, interacts (unavailable)      bg everything else; cav for connected cars

Sources (--source):
  bench         generated scenes (gt_actors tracks: every actor, idc_bench.bench_scene.BenchScenario); --vis needed
  opv2v         OPV2V layout without gt_actors (idc.scene_builder.ScenarioData); --vis needed
  deepaccident  DeepAccident via idc_bench.adapters.deepaccident (every vehicle agent as ego in turn)

Output in --out_dir: labels_v3_<tag>.pkl {'meta', 'frames': {(scene, ts): record}} and objects_v3_<tag>.csv.

Usage:
  python opencood/tools/idc_v3/label_v3.py --source opv2v --data_dir dataset/OPV2V/test \
      --vis ../results/visrecall/visibility_opv2v_test.pkl --out_dir ../results/idc_v3/P0 --tag opv2v_test
"""

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import subprocess
import time
from multiprocessing import Pool

import numpy as np
import yaml

from opencood.tools.idc.geometry import obb_overlap
from opencood.tools.idc.scene_builder import load_cfg as load_base_cfg
from opencood.tools.idc_v3.geom import heading_diff, obb_distance, to_local
from opencood.tools.visrecall.analyze_visrecall import visible_set

LABELER_VERSION = 'v3-planner-free-1'
HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(path=None, overrides=None):
    """idc_config.yaml (keys the scene loaders need) updated by v3_config.yaml and overrides."""
    with open(path or os.path.join(HERE, 'v3_config.yaml')) as f:
        v3 = yaml.safe_load(f)
    return load_base_cfg(None, dict(v3, **(overrides or {})))


def parse_overrides(items):
    out = {}
    for kv in items or []:
        k, v = kv.split('=', 1)
        out[k] = yaml.safe_load(v)
    return out


# ---------------------------------------------------------------------------------------------- interaction
def interaction(e_box, e_valid, o_box, o_valid, dt, cfg):
    """
    e_box, o_box (K+1, 5) world BEV boxes at t, t+dt, ...; e_valid, o_valid (K+1,) bool.
    Returns dict(interacts, path_conflict, approach, pet_hit, pet, dmin, t_int, follower).
    """
    T = int(round(cfg['T_s'] / dt))
    P = cfg['pet_s']
    out = dict(interacts=False, path_conflict=False, approach=False, pet_hit=False,
               pet=math.inf, dmin=math.inf, t_int=math.inf, follower=False)
    if not (e_valid[0] and o_valid[0]):
        return out
    same = np.radians(cfg['same_dir_deg'])
    # follower: behind the ego and same direction at t
    lx, ly = to_local(o_box[0, :2], e_box[0])
    if lx < 0 and abs(ly) <= cfg['follower_lat_m'] and heading_diff(e_box[0, 2], o_box[0, 2]) < same:
        out['follower'] = True
        return out
    M = obb_overlap(e_box[:, None], o_box[None, :]) & e_valid[:, None] & o_valid[None, :]
    if not M.any():
        return out
    out['path_conflict'] = True
    # footprint approach at equal times within T
    k = min(T, len(e_box) - 1)
    both = e_valid[:k + 1] & o_valid[:k + 1]
    if both.any():
        d = obb_distance(e_box[:k + 1], o_box[:k + 1])
        d = np.where(both, d, np.inf)
        j = int(np.argmin(d))
        out['dmin'] = float(d[j])
        if d[j] <= cfg['d_m']:
            out['approach'] = True
            out['t_int'] = j * dt
    # PET over footprint-overlapping pairs
    sd = heading_diff(e_box[:, None, 2], o_box[None, :, 2]) < same
    on_route0 = bool((M[:, 0] & sd[:, 0]).any())
    I, J = np.nonzero(M)
    if len(I):
        gap = np.abs(I - J) * dt
        ok = (gap <= P + 1e-9) & (np.maximum(I, J) <= T)
        sdp = sd[I, J]
        ok &= ~(sdp & ((J > I) | on_route0))
        if ok.any():
            g = gap[ok]
            b = int(np.argmin(g))
            out['pet'] = float(g[b])
            out['pet_hit'] = True
            out['t_int'] = min(out['t_int'], float(I[ok][b] * dt))
        else:
            out['pet'] = float(gap.min())
    out['interacts'] = out['approach'] or out['pet_hit']
    return out


# ---------------------------------------------------------------------------------------------- labels
def condition(hidden, n_peers, interacts, is_cav):
    if is_cav:
        return 'cav'
    if interacts:
        if not hidden:
            return 'C3'
        return 'C0' if n_peers == 0 else ('C1' if n_peers == 1 else 'C2')
    if hidden and n_peers == 1:
        return 'C4'
    return 'bg'


def label_frame(sd, ti, vis_rec, cfg, roles=None):
    """One frame of ScenarioData-like sd (box/valid/ids/id_index/cav_ids/frame_agents/timestamps)."""
    dt = cfg['dt']
    K = int(round(cfg['route_horizon_s'] / dt))
    T = len(sd.timestamps)
    hi = min(ti + K, T - 1)
    n = hi - ti + 1
    ego = sd.cav_ids[0]
    ei = sd.id_index[int(ego)]
    agents = sd.frame_agents(ti)
    cavs = {int(c) for c in sd.cav_ids}
    e_box = np.zeros((K + 1, 5))
    e_val = np.zeros(K + 1, dtype=bool)
    e_box[:n], e_val[:n] = sd.box[ei, ti:hi + 1], sd.valid[ei, ti:hi + 1]
    objs = (vis_rec or {}).get('objects', {})
    rows = []
    for i in np.where(sd.valid[:, ti])[0]:
        if i == ei:
            continue
        oid = int(sd.ids[i])
        rec = objs.get(oid)
        vset = visible_set(rec['vis'], agents, cfg['vis_label'], cfg['vis_tau']) if rec else []
        hidden = ego not in vset
        peers = tuple(k for k in vset if k != ego)
        o_box = np.zeros((K + 1, 5))
        o_val = np.zeros(K + 1, dtype=bool)
        o_box[:n], o_val[:n] = sd.box[i, ti:hi + 1], sd.valid[i, ti:hi + 1]
        it = interaction(e_box, e_val, o_box, o_val, dt, cfg)
        is_cav = oid in cavs and cfg['exclude_cavs']
        cond = condition(hidden, len(peers), it['interacts'], is_cav)
        ego_pts = int(rec['vis'][ego][0]) if rec and ego in rec['vis'] else 0
        rows.append(dict(id=oid, is_cav=oid in cavs, role=(roles or {}).get(oid, 'other'),
                         ego_pts=ego_pts, peers=peers, n_peers=len(peers), hidden=hidden, cond=cond,
                         idc=cond == 'C1', tier2=cond == 'C2' and len(peers) == cfg['tier2_peers'],
                         **it))
    return {'key': (sd.name, sd.timestamps[ti]), 'ti': ti, 'time': float(sd.time[ti]), 'agents': agents,
            'future_s': (n - 1) * dt, 'partial_future': n - 1 < int(round(cfg['T_s'] / dt)),
            'objects': rows}


def role_map(meta):
    """Role per actor id from scenario_meta.yaml (v2 idc_bench and v3 layouts)."""
    r = meta.get('roles', {})
    out = {}
    for name in ('ego', 'hazard', 'conflict', 'occluder'):
        v = r.get(name)
        if v is None:
            continue
        for x in (v if isinstance(v, list) else [v]):
            out[int(x['id'] if isinstance(x, dict) else x)] = 'conflict' if name == 'hazard' else name
    for p in r.get('peers', []):
        out[int(p['id'])] = 'peer_' + str(p.get('mode', p.get('role', '')))
    for b in r.get('background', []):
        out[int(b)] = 'background'
    return out


# ---------------------------------------------------------------------------------------------- jobs
def _frames_of(sd, cfg, vis_of, roles):
    out, skipped = {}, 0
    need = int(round(cfg['min_future_s'] / cfg['dt']))
    for ti in range(len(sd.timestamps)):
        if sd.n_future_steps(ti) < need:
            skipped += 1
            continue
        out[(sd.name, sd.timestamps[ti])] = label_frame(sd, ti, vis_of(ti), cfg, roles)
    return out, skipped


def job_scene(job):
    source, scen_dir, vis, cfg = job
    t = time.time()
    if source == 'bench':
        from opencood.tools.idc_bench.bench_scene import BenchScenario
        sd = BenchScenario(scen_dir, cfg)
        roles = role_map(sd.meta)
        info = {sd.name: {k: sd.meta.get(k) for k in ('type', 'benign_twin', 'town', 'template', 'condition',
                                                       'target_condition', 'matched_set', 'conflict_time_s')}}
    else:
        from opencood.tools.idc.scene_builder import ScenarioData
        sd = ScenarioData(scen_dir, cfg)
        roles, info = {}, {sd.name: {}}
    out, skipped = _frames_of(sd, cfg, lambda ti: vis.get((sd.name, sd.timestamps[ti])), roles)
    print(f'{sd.name}: {len(out)} frames in {time.time() - t:.0f}s', flush=True)
    return out, skipped, info


def job_deepaccident(job):
    root, group, scen, cfg = job
    from opencood.tools.idc_bench.adapters.deepaccident import VEHICLE_AGENTS, DeepAccidentScenario
    out, skipped, info = {}, 0, {}
    for ego in VEHICLE_AGENTS:
        try:
            sd = DeepAccidentScenario(root, group, scen, cfg, ego_agent=ego)
        except (FileNotFoundError, KeyError) as e:
            print(f'skip {group}/{scen}@{ego}: {e}', flush=True)
            continue
        info[sd.name] = {'group': group, 'kind': 'accident' if group.endswith('_accident') else 'normal',
                         'ego_agent': ego, 'colliding': ego in sd.meta['colliding']}
        o, s = _frames_of(sd, cfg, sd.visibility_record, {})
        out.update(o)
        skipped += s
    print(f'{group}/{scen}: {len(out)} frames', flush=True)
    return out, skipped, info


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE).decode().strip()
    except Exception:
        return 'unknown'


CSV_COLS = ['scene', 'ts', 'time', 'id', 'is_cav', 'role', 'ego_pts', 'n_peers', 'hidden', 'cond', 'idc',
            'tier2', 'interacts', 'path_conflict', 'approach', 'pet_hit', 'pet', 'dmin', 't_int', 'follower',
            'partial_future']


def write_csv(frames, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for key in sorted(frames):
            fr = frames[key]
            for r in fr['objects']:
                if r['cond'] == 'bg' and not r['path_conflict']:
                    continue        # keep the CSV small; the pickle has every object
                w.writerow([key[0], key[1], fr['time']] + [r[c] for c in CSV_COLS[3:-1]] + [fr['partial_future']])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', choices=['bench', 'opv2v', 'deepaccident'], required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--vis', default=None)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--config', default=None)
    ap.add_argument('--override', nargs='*', default=[])
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    overrides = parse_overrides(args.override)
    cfg = load_cfg(args.config, overrides)
    if args.source == 'deepaccident':
        from opencood.tools.idc_bench.adapters.deepaccident import list_scenarios
        scen = list_scenarios(args.data_dir)
        if args.scenes:
            scen = [s for s in scen if s[1] in args.scenes]
        jobs, fn = [(args.data_dir, g, s, cfg) for g, s in scen], job_deepaccident
    else:
        with open(args.vis, 'rb') as f:
            vis = pickle.load(f)['frames']
        names = sorted(s for s in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, s)))
        if args.scenes:
            names = [s for s in names if s in args.scenes]
        jobs = [(args.source, os.path.join(args.data_dir, s), {k: v for k, v in vis.items() if k[0] == s}, cfg)
                for s in names]
        fn = job_scene
    frames, skipped, info = {}, 0, {}
    t = time.time()
    with Pool(args.workers) as pool:
        for part, s, inf in pool.imap_unordered(fn, jobs):
            frames.update(part)
            skipped += s
            info.update(inf)
    meta = {'cfg': cfg, 'overrides': overrides, 'source': args.source, 'data_dir': os.path.abspath(args.data_dir),
            'cfg_hash': hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            'git_commit': git_commit(), 'labeler_version': LABELER_VERSION, 'scenes': info,
            'n_frames': len(frames), 'skipped_short_future': skipped, 'runtime_s': time.time() - t}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'labels_v3_{args.tag}.pkl'), 'wb') as f:
        pickle.dump({'meta': meta, 'frames': frames}, f)
    write_csv(frames, os.path.join(args.out_dir, f'objects_v3_{args.tag}.csv'))
    n_obj = sum(1 for fr in frames.values() for r in fr['objects'] if not r['is_cav'])
    n_idc = sum(r['idc'] for fr in frames.values() for r in fr['objects'])
    print(f'saved {len(frames)} frames ({skipped} skipped), {n_obj} object-frames, {n_idc} IDC '
          f'({100.0 * n_idc / max(n_obj, 1):.3f}%), {time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
