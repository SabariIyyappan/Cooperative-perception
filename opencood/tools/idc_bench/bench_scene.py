# -*- coding: utf-8 -*-
"""
Labeler view of a generated scene (brief Section 5).

BenchScenario is idc.scene_builder.ScenarioData with two changes:
  - object tracks come from gt_actors.yaml (every vehicle, not only those some agent's semantic LiDAR hit),
    so hidden hazards are present in the ground-truth futures used for safety evaluation;
  - the ego's reference path is its planned route from scenario_meta.yaml (including turns), from the
    ego's current position onward, instead of its logged positions.
Everything else (agents in comm range, velocities, speed limit, stop lines) is inherited unchanged.
"""

import math
import os

import numpy as np

from opencood.tools.idc.geometry import Path
from opencood.tools.idc.scene_builder import ScenarioData, load_yaml_fast, vehicle_box


class BenchScenario(ScenarioData):
    def __init__(self, scenario_dir, cfg):
        super().__init__(scenario_dir, cfg)
        self.meta = load_yaml_fast(os.path.join(scenario_dir, 'scenario_meta.yaml'))
        gt = load_yaml_fast(os.path.join(scenario_dir, 'gt_actors.yaml'))
        kmh = 1 / 3.6 if cfg['speed_unit'] == 'kmh' else 1.0
        T = len(self.timestamps)
        ids = sorted({int(v) for ts in self.timestamps for v in gt.get(ts, {})})
        self.ids = np.array(ids, dtype=np.int64)
        self.id_index = {o: i for i, o in enumerate(ids)}
        self.box = np.zeros((len(ids), T, 5))
        self.valid = np.zeros((len(ids), T), dtype=bool)
        self.yaml_speed = np.zeros((len(ids), T))
        for ti, ts in enumerate(self.timestamps):
            for vid, e in gt.get(ts, {}).items():
                i = self.id_index[int(vid)]
                self.box[i, ti] = vehicle_box(e)
                self.valid[i, ti] = True
                self.yaml_speed[i, ti] = e['speed'] * kmh
        self.route_xy = np.asarray(self.meta['ego_route_xy'], dtype=np.float64)
        self.conflict_count = int(self.meta['conflict_count'])

    def time_to_conflict(self, ti):
        return (self.conflict_count - int(self.timestamps[ti])) * self.cfg['dt'] / 2

    def reference_path(self, ti, v0):
        """Planned route from the ego's current position onward (straight extension if needed)."""
        ei = self.id_index[int(self.cav_ids[0])]
        return self.reference_path_from(self.box[ei, ti, :2], v0, self.box[ei, ti, 3])

    def reference_path_from(self, pos, v0, half_length):
        """Planned route from position pos onward (used by the closed-loop replay for the simulated ego)."""
        cfg = self.cfg
        k = int(np.argmin(np.linalg.norm(self.route_xy - pos[None], axis=1)))
        xy = np.vstack([pos[None], self.route_xy[k + 1:]])
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        length = float(seg.sum())
        need = max(self.speed_limit, v0) * cfg['proposal_horizon_s'] + cfg['path_min_extra_m'] + half_length
        extended = length < need
        if extended:
            d = xy[-1] - xy[-2]
            yaw = math.atan2(d[1], d[0])
            xy = np.vstack([xy, xy[-1] + (need - length + 1.0) * np.array([math.cos(yaw), math.sin(yaw)])])
        return Path(xy), extended, length
