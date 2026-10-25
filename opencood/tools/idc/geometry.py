# -*- coding: utf-8 -*-
"""
BEV geometry for the IDC planner: oriented boxes as (..., 5) arrays
[x, y, yaw, half_length, half_width] in the world frame, and a resampled
reference path with arc-length projection.
"""

import numpy as np

X, Y, YAW, HL, HW = range(5)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def box_corners(b):
    """(..., 5) -> (..., 4, 2), order front-left, front-right, rear-right, rear-left."""
    c, s = np.cos(b[..., YAW])[..., None], np.sin(b[..., YAW])[..., None]
    lx = np.array([1., 1., -1., -1.]) * b[..., HL][..., None]
    ly = np.array([1., -1., -1., 1.]) * b[..., HW][..., None]
    return np.stack([b[..., X][..., None] + lx * c - ly * s,
                     b[..., Y][..., None] + lx * s + ly * c], axis=-1)


def obb_overlap(a, b):
    """Separating-axis test for two broadcastable box arrays (..., 5) -> bool (...)."""
    d = np.stack([b[..., X] - a[..., X], b[..., Y] - a[..., Y]], axis=-1)
    axes = []
    for yaw in (a[..., YAW], b[..., YAW]):
        c, s = np.cos(yaw), np.sin(yaw)
        axes += [np.stack([c, s], -1), np.stack([-s, c], -1)]
    ua = axes[:2]
    ub = axes[2:]
    sep = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]), dtype=bool)
    for u in axes:
        ra = a[..., HL] * np.abs((u * ua[0]).sum(-1)) + a[..., HW] * np.abs((u * ua[1]).sum(-1))
        rb = b[..., HL] * np.abs((u * ub[0]).sum(-1)) + b[..., HW] * np.abs((u * ub[1]).sum(-1))
        sep |= np.abs((d * u).sum(-1)) > ra + rb
    return ~sep


def segment_hits_box2d(p0, p1, b):
    """Does segment p0->p1 (world, (2,)) intersect box b ((5,))? Slab test in box frame."""
    c, s = np.cos(b[YAW]), np.sin(b[YAW])
    R = np.array([[c, s], [-s, c]])
    q0 = R @ (np.asarray(p0) - b[:2])
    q1 = R @ (np.asarray(p1) - b[:2])
    dq = q1 - q0
    t0, t1 = 0.0, 1.0
    for k, h in ((0, b[HL]), (1, b[HW])):
        if abs(dq[k]) < 1e-9:
            if abs(q0[k]) > h:
                return False
            continue
        ta, tb = (-h - q0[k]) / dq[k], (h - q0[k]) / dq[k]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def relative_angle(ego_xy, ego_yaw, agent_xy):
    """Angle between ego heading and the ego->agent vector (nuPlan get_agent_relative_angle)."""
    v = np.asarray(agent_xy, dtype=np.float64) - np.asarray(ego_xy, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1)
    n = np.where(n < 1e-9, 1e-9, n)
    dot = (np.cos(ego_yaw) * v[..., 0] + np.sin(ego_yaw) * v[..., 1]) / n
    return np.arccos(np.clip(dot, -1.0, 1.0))


class Path:
    """Polyline resampled every `ds` metres; s = arc length from the first point."""

    def __init__(self, xy, ds=0.25):
        xy = np.asarray(xy, dtype=np.float64)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        keep = np.r_[True, seg > 1e-3]
        xy = xy[keep]
        assert len(xy) >= 2, 'path needs two distinct points'
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        n = max(int(np.ceil(s[-1] / ds)) + 1, 2)
        self.s = np.linspace(0.0, s[-1], n)
        self.xy = np.stack([np.interp(self.s, s, xy[:, 0]),
                            np.interp(self.s, s, xy[:, 1])], axis=-1)
        d = np.diff(self.xy, axis=0)
        h = np.arctan2(d[:, 1], d[:, 0])
        self.heading = np.unwrap(np.r_[h, h[-1]])
        # curvature from heading change per metre (smoothed over ~2 m)
        k = np.gradient(self.heading, self.s)
        w = max(int(round(2.0 / ds)), 1)
        self.curvature = np.convolve(k, np.ones(w) / w, mode='same')
        self.length = float(self.s[-1])

    def interpolate(self, s):
        s = np.clip(s, 0.0, self.length)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        yaw = wrap(np.interp(s, self.s, self.heading))
        kappa = np.interp(s, self.s, self.curvature)
        return x, y, yaw, kappa

    def project(self, pts):
        """pts (M, 2) -> (s, d): arc length of the closest point and signed lateral offset."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) > 512:
            parts = [self.project(pts[i:i + 512]) for i in range(0, len(pts), 512)]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        a, b = self.xy[:-1], self.xy[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(-1), 1e-12)
        ap = pts[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(-1) / L2[None], 0.0, 1.0)
        proj = a[None] + t[..., None] * ab[None]
        dist2 = ((pts[:, None, :] - proj) ** 2).sum(-1)
        j = np.argmin(dist2, axis=1)
        idx = np.arange(len(pts))
        s = self.s[j] + t[idx, j] * np.sqrt(L2[j])
        cross = ab[j, 0] * ap[idx, j, 1] - ab[j, 1] * ap[idx, j, 0]
        d = np.sign(cross) * np.sqrt(dist2[idx, j])
        return s, d
