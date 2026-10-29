# -*- coding: utf-8 -*-
"""
DeepAccident -> IDC scene adapter (census, E1/E7).

Layout (val split, verified 2026-10-24):
  <root>/<typeX_subtypeY_{accident|normal}>/<agent>/{label,calib,lidar01}/<scenario>/<scenario>_NNN.{txt,pkl,npz}
  <root>/<typeX_subtypeY_{accident|normal}>/meta/<scenario>.txt
  agents: ego_vehicle, ego_vehicle_behind, other_vehicle, other_vehicle_behind, infrastructure
  label line 0: agent velocity (vx, vy); then one object per line:
    cls x y z l w h yaw vx vy id n_pts visible   (box in the agent's LiDAR frame, full extents, yaw rad)
    id -100 is the labelling agent itself
  calib pkl: ego_to_world, lidar_to_ego (4x4)   -> lidar_to_world = ego_to_world @ lidar_to_ego
  lidar npz: 'data' (N, 4) x y z intensity in the LiDAR frame
  meta line 'agents id: a b c d' lists [ego_vehicle, ego_vehicle_behind, other_vehicle, other_vehicle_behind];
  line ' colliding agents: X Y' names the colliding pair (accident scenarios).
  10 Hz (finite-difference displacement / labelled speed ~ 1 at dt = 0.1 s), speeds in m/s.

Calibration pickles are untrusted downloads: loaded with an unpickler that only allows numpy arrays.

DeepAccidentScenario exposes the attributes of idc.scene_builder.ScenarioData, so its build_frame /
reference_path / virtual_stop and the v1 planner and labeler run unchanged. visibility_record() returns
the per-frame record label_idc.FrameLabeler.label_scene expects (LiDAR point counts per agent, tau rule
applied there; no ray-cast label).
"""

import math
import os
import pickle
import re

import numpy as np

from opencood.tools.idc.scene_builder import ScenarioData
from opencood.tools.visrecall.compute_visibility import points_in_box_count

VEHICLE_AGENTS = ('ego_vehicle', 'ego_vehicle_behind', 'other_vehicle', 'other_vehicle_behind')
RSU = 'infrastructure'
META_KEYS = {'ego': 'ego_vehicle', 'ego_behind': 'ego_vehicle_behind', 'other': 'other_vehicle',
             'other_behind': 'other_vehicle_behind'}
RSU_ID = -1
VEHICLE_CLASSES = {'car', 'van', 'truck', 'bus', 'motorcycle', 'cyclist', 'bicycle'}
_ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype')}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def load_calib(path):
    with open(path, 'rb') as f:
        d = _NumpyOnly(f).load()
    return np.asarray(d['ego_to_world']) @ np.asarray(d['lidar_to_ego'])


def read_label(path):
    with open(path) as f:
        lines = [l.split() for l in f.read().split('\n') if l.strip()]
    head = [float(x) for x in lines[0]]
    objs = []
    for r in lines[1:]:
        objs.append({'cls': r[0], 'xyz': np.array([float(x) for x in r[1:4]]),
                     'lwh': np.array([float(x) for x in r[4:7]]), 'yaw': float(r[7]),
                     'v': np.array([float(r[8]), float(r[9])]), 'id': int(r[10]),
                     'n_pts': int(r[11]), 'visible': r[12] == 'True'})
    return head, objs


def read_meta(path):
    with open(path) as f:
        txt = f.read()
    m = re.search(r'agents id:\s*([-\d ]+)', txt)
    ids = [int(x) for x in m.group(1).split()] if m else []
    c = re.search(r'colliding agents:\s*([a-z_ ]+)', txt)
    colliding = [META_KEYS[k] for k in c.group(1).split() if k in META_KEYS] if c else []
    return {'agent_ids': dict(zip(VEHICLE_AGENTS, ids)), 'colliding': colliding, 'raw': txt}


def list_scenarios(root):
    """[(group, scenario_name)] for every scenario under root."""
    out = []
    for g in sorted(os.listdir(root)):
        meta = os.path.join(root, g, 'meta')
        if os.path.isdir(meta):
            out += [(g, f[:-4]) for f in sorted(os.listdir(meta)) if f.endswith('.txt')]
    return out


class DeepAccidentScenario(ScenarioData):
    """One DeepAccident scenario seen from one vehicle agent as ego."""

    def __init__(self, root, group, scenario, cfg, ego_agent='ego_vehicle', classes=None):
        self.cfg = cfg
        self.dt = cfg['dt']
        self.root, self.group, self.scenario = root, group, scenario
        self.meta = read_meta(os.path.join(root, group, 'meta', scenario + '.txt'))
        self.name = f'{group}/{scenario}@{ego_agent}'
        self.classes = classes
        ids = self.meta['agent_ids']
        agents = [ego_agent] + [a for a in VEHICLE_AGENTS if a != ego_agent] + [RSU]
        self.agent_names = [a for a in agents if os.path.isdir(self._dir(a, 'label'))]
        self.agent_id = {a: (ids[a] if a in ids else RSU_ID) for a in self.agent_names}
        self.cav_ids = [str(self.agent_id[a]) for a in self.agent_names]
        frames = sorted(int(f[-7:-4]) for f in os.listdir(self._dir(ego_agent, 'label')) if f.endswith('.txt'))
        self.frames = frames
        self.timestamps = [f'{i:03d}' for i in frames]
        T = len(frames)
        self.time = (np.array(frames) - frames[0]) * self.dt

        self.lidar_T = {c: np.zeros((T, 4, 4)) for c in self.cav_ids}
        self.lidar_pose = {c: np.zeros((T, 6)) for c in self.cav_ids}
        self.true_pos = {c: np.zeros((T, 6)) for c in self.cav_ids}
        self.cav_speed = {c: np.zeros(T) for c in self.cav_ids}
        self.labels = {c: [None] * T for c in self.cav_ids}
        boxes, speeds, cls, zs = {}, {}, {}, {}
        for ti, fr in enumerate(frames):
            for a, c in zip(self.agent_names, self.cav_ids):
                Tw = load_calib(self._file(a, 'calib', fr, 'pkl'))
                head, objs = read_label(self._file(a, 'label', fr, 'txt'))
                self.lidar_T[c][ti] = Tw
                yaw = math.degrees(math.atan2(Tw[1, 0], Tw[0, 0]))
                self.lidar_pose[c][ti] = [Tw[0, 3], Tw[1, 3], Tw[2, 3], 0.0, yaw, 0.0]
                self.cav_speed[c][ti] = float(np.hypot(head[0], head[1])) if a != RSU else 0.0
                self.labels[c][ti] = objs
                for o in objs:
                    if self.classes is not None and o['cls'] not in self.classes:
                        continue
                    oid = int(c) if o['id'] == -100 else o['id']
                    if oid == RSU_ID or (oid in boxes and ti in boxes[oid]):
                        continue
                    w = Tw @ np.r_[o['xyz'], 1.0]
                    oyaw = o['yaw'] + math.atan2(Tw[1, 0], Tw[0, 0])
                    boxes.setdefault(oid, {})[ti] = np.array([w[0], w[1], oyaw, o['lwh'][0] / 2,
                                                              o['lwh'][1] / 2])
                    speeds.setdefault(oid, {})[ti] = float(np.linalg.norm(o['v'])) if o['id'] != -100 \
                        else self.cav_speed[c][ti]
                    cls[oid] = o['cls']
                    zs.setdefault(oid, {})[ti] = (w[2], o['lwh'][2] / 2)
            for a, c in zip(self.agent_names, self.cav_ids):
                if a != RSU and int(c) in boxes and ti in boxes[int(c)]:
                    b = boxes[int(c)][ti]
                    self.true_pos[c][ti] = [b[0], b[1], 0.0, 0.0, math.degrees(b[2]), 0.0]
        self.ids = np.array(sorted(boxes.keys()), dtype=np.int64)
        self.id_index = {int(o): i for i, o in enumerate(self.ids)}
        self.obj_class = {int(o): cls[int(o)] for o in self.ids}
        self.box = np.zeros((len(self.ids), T, 5))
        self.valid = np.zeros((len(self.ids), T), dtype=bool)
        self.yaml_speed = np.zeros((len(self.ids), T))
        self.box_z = np.zeros((len(self.ids), T, 2))          # world z of the box centre, half height
        for oid, d in boxes.items():
            i = self.id_index[oid]
            for ti, b in d.items():
                self.box[i, ti] = b
                self.valid[i, ti] = True
                self.yaml_speed[i, ti] = speeds[oid][ti]
                self.box_z[i, ti] = zs[oid][ti]
        ego_speed = self.cav_speed[self.cav_ids[0]]
        self.speed_limit = max(float(ego_speed.max()), cfg['speed_limit_min_mps'])

    # ------------------------------------------------------------------ files
    def _dir(self, agent, kind):
        return os.path.join(self.root, self.group, agent, kind, self.scenario)

    def _file(self, agent, kind, frame, ext):
        return os.path.join(self._dir(agent, kind), f'{self.scenario}_{frame:03d}.{ext}')

    # ------------------------------------------------------------------ visibility
    def visibility_record(self, ti, ground_margin=0.2):
        """{'cav_ids', 'objects': {id: {'is_cav', 'vis': {agent: (n_pts, nan, ())}}}} for frame ti."""
        cav_set = {int(c) for c in self.cav_ids}
        rec = {'cav_ids': list(self.cav_ids), 'objects': {}}
        present = np.where(self.valid[:, ti])[0]
        for i in present:
            rec['objects'][int(self.ids[i])] = {'is_cav': int(self.ids[i]) in cav_set, 'vis': {}}
        for a, c in zip(self.agent_names, self.cav_ids):
            z = np.load(self._file(a, 'lidar01', self.frames[ti], 'npz'), allow_pickle=False)
            pts = z['data'][:, :3]
            Tw = self.lidar_T[c][ti]
            pw = (Tw[:3, :3] @ pts.T).T + Tw[:3, 3]
            for i in present:
                oid = int(self.ids[i])
                if oid == int(c):
                    continue
                b = self.box[i, ti]
                zc, hz = self.box_z[i, ti]
                near = np.hypot(pw[:, 0] - b[0], pw[:, 1] - b[1]) < math.hypot(b[3], b[4]) + 0.5
                if not near.any():
                    n = 0
                else:
                    q = pw[near]
                    cy, sy = math.cos(b[2]), math.sin(b[2])
                    dx, dy = q[:, 0] - b[0], q[:, 1] - b[1]
                    loc = np.stack([cy * dx + sy * dy, -sy * dx + cy * dy, q[:, 2] - zc], axis=1)
                    n = points_in_box_count(loc, np.array([b[3], b[4], hz]), ground_margin)
                rec['objects'][oid]['vis'][c] = (n, float('nan'), ())
        return rec
