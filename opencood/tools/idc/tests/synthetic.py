# -*- coding: utf-8 -*-
"""Synthetic scenes for unit tests: straight road along +x, ego at the origin."""

import numpy as np

from opencood.tools.idc.geometry import Path
from opencood.tools.idc.scene_builder import load_cfg


def make_scene(objs, ego_speed=10.0, K=60, speed_limit=12.0, dt=0.1):
    """objs: list of dict(id, x, y, yaw, vx, vy[, hl, hw]) moving at constant velocity (GT = CV)."""
    ids = np.array([o['id'] for o in objs], dtype=np.int64)
    box0 = np.array([[o['x'], o['y'], o.get('yaw', 0.0), o.get('hl', 2.3), o.get('hw', 1.0)]
                     for o in objs]).reshape(-1, 5)
    vel0 = np.array([[o.get('vx', 0.0), o.get('vy', 0.0)] for o in objs]).reshape(-1, 2)
    t = np.arange(K + 1) * dt
    gt = np.repeat(box0[:, None], K + 1, axis=1)
    gt[..., 0] += vel0[:, None, 0] * t
    gt[..., 1] += vel0[:, None, 1] * t
    return {
        'key': ('synthetic', '000000'), 'ti': 0, 'dt': dt,
        'ego': {'id': 1, 'box': np.array([0.0, 0.0, 0.0, 2.4, 1.0]), 'speed': ego_speed},
        'agents': ['1'], 'path': Path(np.array([[0.0, 0.0], [300.0, 0.0]])),
        'path_extended': False, 'path_logged_len': 300.0, 'stop_s': None,
        'speed_limit': speed_limit,
        'objects': {'ids': ids, 'is_cav': np.zeros(len(ids), dtype=bool), 'box0': box0,
                    'vel0': vel0, 'vel_src': np.array(['fd'] * len(ids)), 'row': np.arange(len(ids))},
        'gt': {'ids': ids, 'boxes': gt, 'valid': np.ones(gt.shape[:2], dtype=bool), 'complete': True},
    }


def cfg(**kw):
    return load_cfg(overrides=kw)
