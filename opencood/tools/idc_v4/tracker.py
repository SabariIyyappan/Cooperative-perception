# -*- coding: utf-8 -*-
"""
Detection tracker for RQ1 open-loop outcomes (plan weeks 2-3). It replaces the ground-truth velocities that v2 E7
copied onto detections: every velocity the planner sees now comes from the detections themselves.

- **State:** world-frame BEV centre and velocity, (x, y, vx, vy), with a constant-velocity Kalman filter
  (white-noise acceleration, sigma_a = ACC_STD).
- **Association:** Hungarian on the distance between detections and predicted track centres. Gates: CONF_GATE_M for
  tracks with >= 2 hits, NEW_GATE_M for one-hit tracks (whose velocity is still unknown).
- **Life cycle:** an unmatched detection starts a track; a track dies after MAX_MISSES missed frames.
- **Velocity given to the planner** (`velocity()`), two variants (DECISIONS §6):
  - `track`: the filter's (vx, vy);
  - `heading`: the filter's speed along the detected box heading, so a wrong heading becomes a wrong motion.
  A one-hit track has unknown velocity and is reported as static (0, 0) in both variants.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

ACC_STD = 3.0          # m/s^2, process noise
MEAS_STD = 0.3         # m, detected centre noise
INIT_VEL_STD = 10.0    # m/s, prior on a new track's velocity
CONF_GATE_M = 2.5
NEW_GATE_M = 4.5       # 45 m/s over 0.1 s
MAX_MISSES = 3


class Tracker:
    def __init__(self, dt=0.1):
        self.dt = dt
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * ACC_STD ** 2
        self.H = np.eye(2, 4)
        self.R = np.eye(2) * MEAS_STD ** 2
        self.tracks = []        # dicts: id, x, P, hits, misses
        self._next = 0

    def step(self, centres):
        """Advance one frame with detections `centres` (N, 2), world BEV. -> track id per detection (N,)."""
        centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
        for t in self.tracks:
            t['x'] = self.F @ t['x']
            t['P'] = self.F @ t['P'] @ self.F.T + self.Q
        ids = np.full(len(centres), -1, dtype=np.int64)
        if self.tracks and len(centres):
            pred = np.array([t['x'][:2] for t in self.tracks])
            d = np.linalg.norm(centres[:, None] - pred[None], axis=2)
            gate = np.array([CONF_GATE_M if t['hits'] >= 2 else NEW_GATE_M for t in self.tracks])
            cost = np.where(d <= gate[None], d, 1e6)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    self._update(self.tracks[j], centres[i])
                    ids[i] = self.tracks[j]['id']
        matched = set(ids[ids >= 0].tolist())
        for t in self.tracks:
            if t['id'] not in matched:
                t['misses'] += 1
        self.tracks = [t for t in self.tracks if t['misses'] <= MAX_MISSES]
        for i in np.where(ids < 0)[0]:
            P = np.diag([MEAS_STD ** 2, MEAS_STD ** 2, INIT_VEL_STD ** 2, INIT_VEL_STD ** 2])
            self.tracks.append({'id': self._next, 'x': np.r_[centres[i], 0.0, 0.0], 'P': P, 'hits': 1,
                                'misses': 0})
            ids[i] = self._next
            self._next += 1
        return ids

    def _update(self, t, z):
        y = z - self.H @ t['x']
        S = self.H @ t['P'] @ self.H.T + self.R
        K = t['P'] @ self.H.T @ np.linalg.inv(S)
        t['x'] = t['x'] + K @ y
        t['P'] = (np.eye(4) - K @ self.H) @ t['P']
        t['hits'] += 1
        t['misses'] = 0

    def velocity(self, track_id, yaw=None, mode='track'):
        """Planner velocity (vx, vy) of a track. mode 'heading' needs the detected box yaw (rad)."""
        t = next((t for t in self.tracks if t['id'] == track_id), None)
        if t is None or t['hits'] < 2:
            return np.zeros(2)
        v = t['x'][2:].copy()
        if mode == 'heading':
            return np.linalg.norm(v) * np.array([np.cos(yaw), np.sin(yaw)])
        return v
