# -*- coding: utf-8 -*-
"""
Convert generated scenes to MDrive scenario folders (plan Track M, step M2), so state-of-the-art cooperative driving
systems (CoDriving, perception-swap agents) drive our scenarios live in CARLA 0.9.12.

Mapping (decisions in DECISIONS.md section 9):
  ego        MDrive ego 0, route = planned route (scenario_meta ego_route_xy) from its logged start, every ~4 m
  peers      MDrive egos 1..n (MDrive's cooperators must be system-driven egos to carry sensors); route = their
             logged trajectory
  hazard, occluder, background
             MDrive npc in replay mode: timed waypoints from gt_actors.yaml (every recorded frame, 0.1 s)
The system drives the ego at its own speed, while replay is timed from scenario start. --ego_speed shifts every
replayed actor in time so the hazard reaches the conflict point when an ego at that speed would (default: the
logged ego speed, no shift). Set it from a measured run of the system (M1).

Usage:
  python opencood/tools/idc_bench/to_mdrive.py --data_dir ../data/idc_bench/pilot_s --types s2_crossing \
      --out_dir ../tools/MDrive/scenarioset/idc_bench --ego_speed 6.0
"""

import argparse
import json
import math
import os

import numpy as np

from opencood.tools.idc.scene_builder import load_yaml_fast

DT = 0.05          # simulation step; timestamp keys count steps


def _wp(x, y, z, yaw, t=None):
    a = f'pitch="0.000000" roll="0.000000" x="{x:.6f}" y="{y:.6f}" yaw="{yaw:.6f}" z="{z:.6f}"'
    return f'    <waypoint {a}' + (f' time="{t:.6f}"' if t is not None else '') + ' />'


def _route_xml(route_id, town, role, wps, extra=''):
    return ("<?xml version='1.0' encoding='utf-8'?>\n<routes>\n"
            f'  <route id="{route_id}" town="{town}" role="{role}"{extra}>\n' + '\n'.join(wps) +
            '\n  </route>\n</routes>\n')


def _thin(xy, step):
    out, acc = [xy[0]], 0.0
    for a, b in zip(xy[:-1], xy[1:]):
        acc += float(np.linalg.norm(b - a))
        if acc >= step:
            out.append(b)
            acc = 0.0
    if not np.allclose(out[-1], xy[-1]):
        out.append(xy[-1])
    return np.asarray(out)


def _yaws(xy):
    d = np.diff(xy, axis=0)
    y = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return np.r_[y, y[-1]]


def convert(scen_dir, out_root, ego_speed=None):
    meta = load_yaml_fast(os.path.join(scen_dir, 'scenario_meta.yaml'))
    gt = load_yaml_fast(os.path.join(scen_dir, 'gt_actors.yaml'))
    name, town, roles = os.path.basename(scen_dir.rstrip('/')), meta['town'], meta['roles']
    tss = sorted(gt, key=int)
    t0 = int(tss[0])
    route_id = name
    out = os.path.join(out_root, name)
    os.makedirs(os.path.join(out, 'actors', 'npc'), exist_ok=True)

    def track(vid):
        return [(int(ts), gt[ts][vid]) for ts in tss if vid in gt[ts]]

    ego = int(roles['ego'])
    ego_xy = np.asarray(meta['ego_route_xy'], dtype=np.float64)
    start = np.asarray(track(ego)[0][1]['location'][:2])
    k = int(np.argmin(np.linalg.norm(ego_xy - start[None], axis=1)))
    ego_xy = _thin(np.vstack([start, ego_xy[k + 1:]]), 4.0)
    # time shift so the hazard meets an ego driving at ego_speed
    cxy = np.asarray(meta['conflict_xy'])
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ego_xy, axis=0), axis=1))]
    d_conf = float(seg[int(np.argmin(np.linalg.norm(ego_xy - cxy[None], axis=1)))])
    t_conf_log = (int(meta['conflict_count']) - t0) * DT
    shift = 0.0 if not ego_speed else d_conf / ego_speed - t_conf_log

    manifest = {'ego': [], 'npc': [], 'static': [], 'pedestrian': [], 'bicycle': []}
    egos = [ego] + [int(p['id']) for p in roles['peers']]
    for i, vid in enumerate(egos):
        if i == 0:
            xy = ego_xy
        else:
            xy = _thin(np.asarray([e['location'][:2] for _, e in track(vid)]), 4.0)
            if len(xy) < 2:
                xy = np.vstack([xy, xy[-1] + 1e-3])
        z = track(vid)[0][1]['location'][2]
        f = f'{town.lower()}_custom_ego_vehicle_{i}.xml'
        with open(os.path.join(out, f), 'w') as fh:
            fh.write(_route_xml(route_id, town, 'ego', [_wp(x, y, z, yw) for (x, y), yw in zip(xy, _yaws(xy))]))
        manifest['ego'].append({'file': f, 'kind': 'ego', 'name': f[:-4], 'route_id': route_id, 'town': town,
                                'idc_role': 'ego' if i == 0 else 'peer_' + roles['peers'][i - 1]['mode'],
                                'carla_id_logged': vid})
    others = [(int(roles['hazard']), 'hazard')]
    if roles.get('occluder') is not None:
        others.append((int(roles['occluder']), 'occluder'))
    others += [(int(b), 'background') for b in roles.get('background', [])]
    for vid, role in others:
        tr = track(vid)
        if not tr:
            continue
        wps = [_wp(e['location'][0], e['location'][1], e['location'][2], e['angle'][1],
                   max((ts - t0) * DT + shift, 0.0)) for ts, e in tr]
        f = os.path.join('actors', 'npc', f'{town.lower()}_custom_{role}_{vid}_npc.xml')
        model = tr[0][1].get('bp_id', 'vehicle.tesla.model3')
        with open(os.path.join(out, f), 'w') as fh:
            fh.write(_route_xml(route_id, town, 'npc', wps,
                                f' control_mode="replay" model="{model}" snap_to_road="false"'))
        manifest['npc'].append({'file': f, 'route_id': route_id, 'town': town, 'name': f'{role}_{vid}',
                                'kind': 'npc', 'model': model, 'control_mode': 'replay', 'idc_role': role,
                                'carla_id_logged': vid})
    with open(os.path.join(out, 'actors_manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    return {'scene': name, 'egos': len(egos), 'npcs': len(manifest['npc']), 'time_shift_s': shift,
            'ego_dist_to_conflict_m': d_conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--types', nargs='*', default=None)
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--ego_speed', type=float, default=None, help='m/s; default: logged timing (no shift)')
    args = ap.parse_args()
    scen = args.scenes or sorted(s for s in os.listdir(args.data_dir)
                                 if os.path.isfile(os.path.join(args.data_dir, s, 'scenario_meta.yaml')))
    if args.types:
        scen = [s for s in scen if any(s.startswith(t) for t in args.types)]
    for s in scen:
        print(convert(os.path.join(args.data_dir, s), args.out_dir, args.ego_speed))


if __name__ == '__main__':
    main()
