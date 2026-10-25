# -*- coding: utf-8 -*-
"""
IDC stage 6: kinematic criticality heuristics per object, from the state at t only
(constant velocity), for the H2 comparison against planner-based IDC labels.

  dist        BEV centre distance to the ego (score = -dist)
  inv_ttc     1 / TTC with ego and object both at constant velocity (ego along its yaw)
  inv_ttc_path 1 / TTC with the ego moving along its reference path at constant speed
  rtl         |relative velocity| / distance^2   (RTL-style kinematic weight, as
              described in implementation.md)
TTC is the first overlap of the two boxes within `max_t`, sampled every dt.
"""

import numpy as np

from opencood.tools.idc.geometry import HL, HW, X, Y, YAW, obb_overlap

HEURISTICS = ('dist', 'inv_ttc', 'inv_ttc_path', 'rtl')


def _first_overlap(ego_traj, obj_traj, dt):
    """ego_traj (T,5), obj_traj (N,T,5) -> (N,) first overlap time (inf if none)."""
    hit = obb_overlap(ego_traj[None], obj_traj)
    out = np.full(len(obj_traj), np.inf)
    any_hit = hit.any(axis=1)
    out[any_hit] = np.argmax(hit[any_hit], axis=1) * dt
    return out


def heuristic_scores(scene, max_t=10.0):
    ob = scene['objects']
    dt = scene['dt']
    N = len(ob['ids'])
    if N == 0:
        return {h: np.zeros(0) for h in HEURISTICS}
    ego = scene['ego']
    eb, v0 = ego['box'], ego['speed']
    t = np.arange(int(round(max_t / dt)) + 1) * dt
    obj = np.repeat(ob['box0'][:, None], len(t), axis=1)
    obj[..., X] += ob['vel0'][:, None, 0] * t
    obj[..., Y] += ob['vel0'][:, None, 1] * t

    straight = np.repeat(eb[None], len(t), axis=0)
    straight[:, X] += np.cos(eb[YAW]) * v0 * t
    straight[:, Y] += np.sin(eb[YAW]) * v0 * t

    x, y, yaw, _ = scene['path'].interpolate(v0 * t)
    along = np.stack([x, y, yaw, np.full_like(t, eb[HL]), np.full_like(t, eb[HW])], axis=-1)

    d = np.linalg.norm(ob['box0'][:, :2] - eb[:2], axis=1)
    ego_v = v0 * np.array([np.cos(eb[YAW]), np.sin(eb[YAW])])
    vrel = np.linalg.norm(ob['vel0'] - ego_v, axis=1)
    ttc_s = _first_overlap(straight, obj, dt)
    ttc_p = _first_overlap(along, obj, dt)
    return {
        'dist': -d,
        'inv_ttc': np.where(np.isfinite(ttc_s), 1.0 / np.maximum(ttc_s, dt), 0.0),
        'inv_ttc_path': np.where(np.isfinite(ttc_p), 1.0 / np.maximum(ttc_p, dt), 0.0),
        'rtl': vrel / np.maximum(d, 1.0) ** 2,
    }
