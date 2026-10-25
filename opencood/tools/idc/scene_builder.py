# -*- coding: utf-8 -*-
"""
IDC stage 2: planner scenes from OPV2V yaml files (no point clouds, no model).

For one scenario, all CAV yamls of all timestamps are loaded once. A track per
actor id holds its BEV box in the world frame at every timestamp where any CAV
lists it (union of `vehicles`, first CAV wins, as compute_visibility.py) or,
for CAVs, from the CAV's own `true_ego_pos`.

A frame scene (build_frame) contains, all in the world BEV frame:
  ego        : id, box (5,), speed [m/s], yaw
  agents     : CAV ids within comm_range of the ego (clean lidar poses), ego first
  path       : geometry.Path from the ego's logged future positions, straight
               extension when too short (flagged)
  stop_s     : arc length of a virtual stop line or None
  speed_limit: proxy [m/s]
  objects    : ids (N,), is_cav (N,), box0 (N,5), vel0 (N,2), vel_src (N,)
  gt         : boxes (N_all, K+1, 5), valid (N_all, K+1) for the ground-truth
               future of every actor seen at t..t+K (ids in gt_ids)
Units: yaml speeds are km/h (converted here).

Usage (smoke test):
  python opencood/tools/idc/scene_builder.py --data_dir dataset/OPV2V/test --scenario 2021_08_18_19_48_05
"""

import argparse
import math
import os
import re
from collections import OrderedDict

import numpy as np
import yaml

from opencood.tools.idc.geometry import Path, relative_angle, wrap

CAV_HALF_EXTENT = (2.45, 1.06)      # as compute_visibility.CAV_HALF_EXTENT (BEV part)


class _Loader(yaml.CLoader):          # full loader like the library: some yamls hold numpy scalars
    pass


# same float resolver as opencood.hypes_yaml.yaml_utils.load_yaml (accepts 1e-05)
_Loader.add_implicit_resolver(
    'tag:yaml.org,2002:float',
    re.compile(r'''^(?:
     [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$''', re.X),
    list('-+0123456789.'))


def load_yaml_fast(path):
    with open(path, 'r') as f:
        return yaml.load(f, Loader=_Loader)


def cav_order(scenario_dir, max_cav):
    """CAV folder order of OPV2VBaseDataset / compute_visibility.scenario_frames."""
    cav_list = sorted([x for x in os.listdir(scenario_dir)
                       if os.path.isdir(os.path.join(scenario_dir, x))])
    if int(cav_list[0]) < 0:
        cav_list = cav_list[1:] + [cav_list[0]]
    return cav_list[:max_cav]


def vehicle_box(obj):
    """yaml `vehicles` entry -> BEV box [x, y, yaw, hl, hw] (box centre as compute_visibility)."""
    loc, ctr, ang, ext = obj['location'], obj.get('center', [0, 0, 0]), obj['angle'], obj['extent']
    return np.array([loc[0] + ctr[0], loc[1] + ctr[1], math.radians(ang[1]),
                     ext[0], ext[1]], dtype=np.float64)


class ScenarioData:
    def __init__(self, scenario_dir, cfg, ego_index=0):
        """ego_index > 0 treats another CAV as ego (label-statistics multiplier only)."""
        self.name = os.path.basename(scenario_dir.rstrip('/'))
        self.cfg = cfg
        self.dt = cfg['dt']
        kmh = 1 / 3.6 if cfg['speed_unit'] == 'kmh' else 1.0
        self.cav_ids = cav_order(scenario_dir, cfg['max_cav'])
        if ego_index:
            self.cav_ids = [self.cav_ids[ego_index]] + [c for i, c in enumerate(self.cav_ids) if i != ego_index]
            self.name = f'{self.name}@{self.cav_ids[0]}'
        ego_dir = os.path.join(scenario_dir, self.cav_ids[0])
        self.timestamps = sorted(f[:-5] for f in os.listdir(ego_dir)
                                 if f.endswith('.yaml') and 'additional' not in f)
        T = len(self.timestamps)
        ts_int = np.array([int(t) for t in self.timestamps])
        # timestamp keys step by 2 -> dt per key step; time of each frame
        self.time = (ts_int - ts_int[0]) / 2.0 * self.dt

        self.lidar_pose = {c: np.zeros((T, 6)) for c in self.cav_ids}
        self.true_pos = {c: np.zeros((T, 6)) for c in self.cav_ids}
        self.cav_speed = {c: np.zeros(T) for c in self.cav_ids}
        boxes, speeds = {}, {}          # id -> {ti: box}, id -> {ti: yaml speed m/s}
        for ti, ts in enumerate(self.timestamps):
            seen = set()
            for c in self.cav_ids:
                p = load_yaml_fast(os.path.join(scenario_dir, c, ts + '.yaml'))
                self.lidar_pose[c][ti] = p['lidar_pose']
                self.true_pos[c][ti] = p['true_ego_pos']
                self.cav_speed[c][ti] = p['ego_speed'] * kmh
                for oid, obj in p['vehicles'].items():
                    oid = int(oid)
                    if oid in seen:
                        continue
                    seen.add(oid)
                    boxes.setdefault(oid, {})[ti] = vehicle_box(obj)
                    speeds.setdefault(oid, {})[ti] = obj['speed'] * kmh
            for c in self.cav_ids:      # CAV bodies not listed by any peer
                cid = int(c)
                if cid not in seen:
                    tp = self.true_pos[c][ti]
                    boxes.setdefault(cid, {})[ti] = np.array(
                        [tp[0], tp[1], math.radians(tp[4]), *CAV_HALF_EXTENT])
                    speeds.setdefault(cid, {})[ti] = self.cav_speed[c][ti]
        self.ids = np.array(sorted(boxes.keys()), dtype=np.int64)
        self.id_index = {int(o): i for i, o in enumerate(self.ids)}
        self.box = np.zeros((len(self.ids), T, 5))
        self.valid = np.zeros((len(self.ids), T), dtype=bool)
        self.yaml_speed = np.zeros((len(self.ids), T))
        for oid, d in boxes.items():
            i = self.id_index[oid]
            for ti, b in d.items():
                self.box[i, ti] = b
                self.valid[i, ti] = True
                self.yaml_speed[i, ti] = speeds[oid][ti]
        ego_speed = self.cav_speed[self.cav_ids[0]]
        self.speed_limit = max(float(ego_speed.max()), cfg['speed_limit_min_mps'])

    # ------------------------------------------------------------------ helpers
    def velocity(self, i, ti):
        """Finite difference t-1 -> t, fallback yaml speed along yaw. Returns (vx, vy, src)."""
        if ti > 0 and self.valid[i, ti - 1] and self.valid[i, ti]:
            dt = self.time[ti] - self.time[ti - 1]
            v = (self.box[i, ti, :2] - self.box[i, ti - 1, :2]) / dt
            return v[0], v[1], 'fd'
        sp, yaw = self.yaml_speed[i, ti], self.box[i, ti, 2]
        return sp * math.cos(yaw), sp * math.sin(yaw), 'yaml'

    def frame_agents(self, ti):
        """Agents of the intermediate-fusion dataset: within comm_range of the ego (clean poses)."""
        ego = self.lidar_pose[self.cav_ids[0]][ti]
        out = []
        for c in self.cav_ids:
            p = self.lidar_pose[c][ti]
            if math.hypot(p[0] - ego[0], p[1] - ego[1]) <= self.cfg['comm_range']:
                out.append(c)
        return out

    def n_future_steps(self, ti):
        return len(self.timestamps) - 1 - ti

    # ------------------------------------------------------------------ scene
    def build_frame(self, ti, K=None):
        cfg = self.cfg
        K = K if K is not None else int(round(cfg['horizon_s'] / self.dt))
        ego_c = self.cav_ids[0]
        ego_id = int(ego_c)
        ei = self.id_index[ego_id]
        ego_box = self.box[ei, ti].copy()
        v0 = max(float(self.cav_speed[ego_c][ti]), 0.0)     # ego_speed can be slightly negative
        agents = self.frame_agents(ti)

        # objects present at t (all actors except the ego)
        present = np.where(self.valid[:, ti])[0]
        present = present[present != ei]
        vel, src = np.zeros((len(present), 2)), []
        for j, i in enumerate(present):
            vx, vy, s = self.velocity(i, ti)
            vel[j] = (vx, vy)
            src.append(s)
        cav_set = set(int(c) for c in self.cav_ids)
        objects = {
            'ids': self.ids[present].copy(),
            'is_cav': np.array([int(o) in cav_set for o in self.ids[present]], dtype=bool),
            'box0': self.box[present, ti].copy(),
            'vel0': vel,
            'vel_src': np.array(src),
            'row': present,
        }

        # ground-truth futures of every actor seen at t..t+K (not the ego)
        hi = min(ti + K, len(self.timestamps) - 1)
        rows = np.where(self.valid[:, ti:hi + 1].any(axis=1))[0]
        rows = rows[rows != ei]
        gt_box = np.zeros((len(rows), K + 1, 5))
        gt_valid = np.zeros((len(rows), K + 1), dtype=bool)
        n = hi - ti + 1
        gt_box[:, :n] = self.box[rows, ti:hi + 1]
        gt_valid[:, :n] = self.valid[rows, ti:hi + 1]

        path, extended, logged_len = self.reference_path(ti, v0)
        stop_s = self.virtual_stop(ti, path) if cfg['virtual_stop_lines'] else None
        return {
            'key': (self.name, self.timestamps[ti]), 'ti': ti, 'dt': self.dt,
            'ego': {'id': ego_id, 'box': ego_box, 'speed': v0},
            'agents': agents, 'path': path, 'path_extended': extended,
            'path_logged_len': logged_len,
            'stop_s': stop_s, 'speed_limit': self.speed_limit,
            'objects': objects,
            'gt': {'ids': self.ids[rows].copy(), 'boxes': gt_box, 'valid': gt_valid,
                   'complete': hi == ti + K},
        }

    def reference_path(self, ti, v0):
        """Logged ego box centres t..t+path_horizon; straight extension if too short.
        Returns (Path, extended, logged length)."""
        cfg = self.cfg
        ei = self.id_index[int(self.cav_ids[0])]
        n = int(round(cfg['path_horizon_s'] / self.dt))
        hi = min(ti + n, len(self.timestamps) - 1)
        xy = self.box[ei, ti:hi + 1, :2]
        yaw_end = self.box[ei, hi, 2]
        need = max(self.speed_limit, v0) * cfg['proposal_horizon_s'] + cfg['path_min_extra_m'] \
            + self.box[ei, ti, 3]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1) if len(xy) > 1 else np.zeros(0)
        length = float(seg.sum())
        extended = length < need
        if extended:
            if len(xy) >= 2 and seg[-1] > 0.05:
                d = xy[-1] - xy[-2]
                yaw_end = math.atan2(d[1], d[0])
            extra = need - length + 1.0
            end = xy[-1] + extra * np.array([math.cos(yaw_end), math.sin(yaw_end)])
            xy = np.vstack([xy, end])
        return Path(xy), extended, length

    def virtual_stop(self, ti, path):
        """
        If the logged ego comes to a stop within the proposal horizon and no actor
        is just ahead of it at that moment, the stop is attributed to traffic control
        (OPV2V has no signal states) and a static stop line is placed at the logged
        front bumper (used like PDM's red-light token: leading agent only).
        """
        cfg = self.cfg
        ego_c = self.cav_ids[0]
        ei = self.id_index[int(ego_c)]
        n = int(round(cfg['proposal_horizon_s'] / self.dt))
        hi = min(ti + n, len(self.timestamps) - 1)
        for tj in range(ti, hi + 1):
            if self.cav_speed[ego_c][tj] >= cfg['stop_speed_mps']:
                continue
            eb = self.box[ei, tj]
            others = np.where(self.valid[:, tj])[0]
            others = others[others != ei]
            if len(others):
                d = np.linalg.norm(self.box[others, tj, :2] - eb[:2], axis=1)
                ang = relative_angle(eb[:2], eb[2], self.box[others, tj, :2])
                if np.any((d < cfg['stop_lead_dist_m']) & (ang < math.radians(cfg['agent_ahead_deg']))):
                    return None     # stop explained by a lead vehicle
            s, _ = path.project(eb[None, :2])
            return float(s[0] + eb[3])
        return None


def load_cfg(path=None, overrides=None):
    path = path or os.path.join(os.path.dirname(__file__), 'idc_config.yaml')
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--scenario', required=True)
    args = ap.parse_args()
    cfg = load_cfg()
    sd = ScenarioData(os.path.join(args.data_dir, args.scenario), cfg)
    print(sd.name, 'cavs', sd.cav_ids, 'frames', len(sd.timestamps), 'actors', len(sd.ids),
          'speed_limit', round(sd.speed_limit, 2))
    fr = sd.build_frame(10)
    print('agents', fr['agents'], 'objects', len(fr['objects']['ids']), 'gt actors',
          len(fr['gt']['ids']), 'path len', round(fr['path'].length, 1),
          'extended', fr['path_extended'], 'stop_s', fr['stop_s'])


if __name__ == '__main__':
    main()
