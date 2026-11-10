# -*- coding: utf-8 -*-
"""
BEV helpers for v3 on top of idc.geometry (boxes are (..., 5) arrays [x, y, yaw, half_length, half_width]).
"""

import numpy as np

from opencood.tools.idc.geometry import box_corners, obb_overlap, wrap


def _point_segment_dist(p, a, b):
    """p (..., 2), a/b (..., 2) -> distance (...)."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def obb_distance(a, b):
    """Minimum distance between the footprints of broadcastable box arrays (..., 5); 0 when they overlap."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    ca, cb = box_corners(a), box_corners(b)                         # (..., 4, 2)
    ea0, ea1 = ca, np.roll(ca, -1, axis=-2)                         # edges of a
    eb0, eb1 = cb, np.roll(cb, -1, axis=-2)
    d1 = _point_segment_dist(ca[..., :, None, :], eb0[..., None, :, :], eb1[..., None, :, :])
    d2 = _point_segment_dist(cb[..., :, None, :], ea0[..., None, :, :], ea1[..., None, :, :])
    d = np.minimum(d1.min(axis=(-1, -2)), d2.min(axis=(-1, -2)))
    return np.where(obb_overlap(a, b), 0.0, d)


def heading_diff(a, b):
    """Absolute heading difference in [0, pi]."""
    return np.abs(wrap(np.asarray(a) - np.asarray(b)))


def to_local(xy, box):
    """World points (..., 2) into the frame of box (5,): x forward, y left."""
    c, s = np.cos(box[2]), np.sin(box[2])
    d = np.asarray(xy, dtype=np.float64) - box[:2]
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], axis=-1)
