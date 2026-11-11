# -*- coding: utf-8 -*-
"""
Planning primitives for the constructive generator (brief §4.2). Pure numpy apart from the optional
`World.cast_ray` map check, so the geometry is unit-testable without a CARLA server.

  Motion        speed keyframes [(t, v)] (piecewise-linear speed, s(t) integrated exactly) plus lateral moves
                [(t0, duration, from_m, to_m)] with a smoothstep profile; +lateral = right of the route (CARLA y)
  RouteXY       numeric copy of an idc_bench.scenarios.Route (xy, z, yaw in degrees, arc length s)
  Role          planned actor: name, kind (ego, conflict, occluder, peer, background), route, motion, half extent
                (hl, hw), height, blueprint, connected flag
  boxes()       (T, 5) BEV boxes [x, y, yaw_rad, hl, hw] of a role at times T (same convention as label_v3)
  sight()       share of LiDAR rays from an observer role to a target role that are blocked, over times T:
                2.5-D ray test against the blocker roles' boxes (ray height at the box footprint vs box height)
                and, when a world is given, CARLA ray casting against static map geometry
  swept_clear() a role's footprint never overlaps another role's footprint at the same time (except listed pairs)

Times are absolute simulation seconds from the first tick (the recorder warm-up included), as idc_bench uses.
"""

import math

import numpy as np

LIDAR_MOUNT_X, LIDAR_Z = -0.5, 1.9         # idc_bench.recorder.LIDAR_MOUNT
TARGET_H = (0.4, 0.8, 1.2)                 # target sample heights above ground [m]
CABIN_L, BODY_H = 0.55, 0.55               # car shape: full-height cabin over 55 % of the length, body 55 % of height
SHAPES = {'vehicle.nissan.patrol': (0.85, 0.8), 'vehicle.jeep.wrangler_rubicon': (0.85, 0.8)}   # boxy SUVs
NON_BLOCKING = {'Roads', 'Sidewalks', 'RoadLines', 'Ground', 'Terrain', 'Vehicles', 'Pedestrians', 'Water',
                'Sky', 'Unlabeled', 'NONE', 'Rider', 'Bicycle', 'Motorcycle', 'Car', 'Truck', 'Bus', 'Train'}


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u * u - 2 * u ** 3


class Motion(object):
    def __init__(self, s0, keys, lat0=0.0, lat_moves=()):
        """keys: [(t, v)] sorted by t; speed is constant before the first and after the last key."""
        self.s0 = float(s0)
        k = sorted((float(t), float(v)) for t, v in keys)
        self.kt = np.array([x[0] for x in k])
        self.kv = np.array([x[1] for x in k])
        seg = np.diff(self.kt) * (self.kv[:-1] + self.kv[1:]) / 2.0
        self.ks = np.r_[0.0, np.cumsum(seg)]            # s - s0 at each key time, relative to t = kt[0]
        self.lat0 = float(lat0)
        self.lat_moves = [tuple(float(x) for x in m) for m in lat_moves]

    @classmethod
    def const(cls, s0, v, lat0=0.0, lat_moves=()):
        return cls(s0, [(0.0, v)], lat0, lat_moves)

    def speed(self, t):
        return np.interp(t, self.kt, self.kv)

    def s(self, t):
        t = np.asarray(t, dtype=np.float64)
        t0 = self.kt[0]
        out = np.empty_like(t)
        before = t <= t0
        out[before] = self.kv[0] * (t[before] - t0)
        after = t >= self.kt[-1]
        out[after] = self.ks[-1] + self.kv[-1] * (t[after] - self.kt[-1])
        mid = ~before & ~after
        if mid.any():
            tm = t[mid]
            i = np.clip(np.searchsorted(self.kt, tm, side='right') - 1, 0, len(self.kt) - 2)
            dt = tm - self.kt[i]
            a = (self.kv[i + 1] - self.kv[i]) / np.maximum(self.kt[i + 1] - self.kt[i], 1e-9)
            out[mid] = self.ks[i] + self.kv[i] * dt + 0.5 * a * dt * dt
        return self.s0 + out

    def lateral(self, t):
        t = np.asarray(t, dtype=np.float64)
        lat = np.full_like(t, self.lat0)
        for t0, dur, a, b in self.lat_moves:
            lat = lat + (b - a) * smoothstep((t - t0) / max(dur, 1e-6))
        return lat

    def shifted(self, dt=0.0, ds=0.0):
        """Same profile dt seconds later and ds metres further along the route."""
        return Motion(self.s0 + ds, [(t + dt, v) for t, v in zip(self.kt, self.kv)], self.lat0,
                      [(m[0] + dt,) + m[1:] for m in self.lat_moves])

    def as_dict(self):
        return {'s0': self.s0, 'keys': [[float(t), float(v)] for t, v in zip(self.kt, self.kv)],
                'lat0': self.lat0, 'lat_moves': [list(m) for m in self.lat_moves]}


class RouteXY(object):
    """Numeric route: xy (N, 2), z (N,), yaw_deg (N,), s (N,)."""

    def __init__(self, xy, z, yaw_deg):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.z = np.asarray(z, dtype=np.float64)
        self.yaw = np.unwrap(np.radians(np.asarray(yaw_deg, dtype=np.float64)))
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]
        self.length = float(self.s[-1])

    @classmethod
    def from_route(cls, route):
        return cls(route.xy, route.z, route.yaw)

    def pose(self, s, lat=0.0):
        """Arrays s, lat -> x, y, z, yaw_rad (clamped to the route, like scenarios.Route.pose)."""
        s = np.clip(np.asarray(s, dtype=np.float64), 0.0, self.length)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        z = np.interp(s, self.s, self.z)
        yaw = np.interp(s, self.s, self.yaw)
        lat = np.asarray(lat, dtype=np.float64)
        return x - lat * np.sin(yaw), y + lat * np.cos(yaw), z, yaw

    def project(self, xy):
        d = np.linalg.norm(self.xy - np.asarray(xy, dtype=np.float64)[None], axis=1)
        i = int(np.argmin(d))
        return float(self.s[i]), float(d[i])


class Role(object):
    def __init__(self, name, kind, route, motion, hl=2.3, hw=1.0, height=1.5, bp=None, cav=False, tag=None):
        self.name, self.kind = name, kind
        self.route = route                       # idc_bench.scenarios.Route (for the CARLA actor)
        self.rxy = RouteXY.from_route(route)
        self.motion = motion
        self.hl, self.hw, self.height = float(hl), float(hw), float(height)
        self.bp, self.cav, self.tag = bp, bool(cav), tag
        # blocking shape: full-height cabin over this share of the length, lower body at this share of the height
        self.cabin_l, self.body_h = SHAPES.get(bp, (CABIN_L, BODY_H))

    def state(self, t):
        t = np.asarray(t, dtype=np.float64)
        s = self.motion.s(t)
        lat = self.motion.lateral(t)
        x, y, z, yaw = self.rxy.pose(s, lat)
        # heading follows the lateral motion (as scenarios.Kinematic.target)
        dl = (self.motion.lateral(t + 0.05) - self.motion.lateral(t - 0.05)) / 0.1
        yaw = yaw + np.arctan2(dl, np.maximum(self.motion.speed(t), 0.1))
        return x, y, z, yaw

    def boxes(self, times):
        x, y, _, yaw = self.state(times)
        n = len(np.atleast_1d(times))
        return np.stack([x, y, yaw, np.full(n, self.hl), np.full(n, self.hw)], axis=-1)

    def meta(self):
        return {'name': self.name, 'kind': self.kind, 'bp': self.bp, 'cav': self.cav, 'tag': self.tag,
                'motion': self.motion.as_dict(), 'extent': [self.hl, self.hw, self.height / 2]}


# ---------------------------------------------------------------------------------------------- sight lines
def _target_points(box):
    """5 BEV sample points on a box: centre and the four side midpoints pulled 20 % inward."""
    x, y, yaw, hl, hw = box
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(0.0, 0.0), (0.8 * hl, 0.0), (-0.8 * hl, 0.0), (0.0, 0.8 * hw), (0.0, -0.8 * hw)]
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def _seg_box_interval(p0, p1, box):
    """Parameter interval [t0, t1] in [0, 1] where segment p0->p1 is inside BEV box, or None."""
    x, y, yaw, hl, hw = box
    c, s = math.cos(yaw), math.sin(yaw)
    q0 = ((p0[0] - x) * c + (p0[1] - y) * s, -(p0[0] - x) * s + (p0[1] - y) * c)
    q1 = ((p1[0] - x) * c + (p1[1] - y) * s, -(p1[0] - x) * s + (p1[1] - y) * c)
    t0, t1 = 0.0, 1.0
    for k, h in ((0, hl), (1, hw)):
        d = q1[k] - q0[k]
        if abs(d) < 1e-9:
            if abs(q0[k]) > h:
                return None
            continue
        a, b = (-h - q0[k]) / d, (h - q0[k]) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return None
    return t0, t1


def ray_blocked_by_boxes(p0, z0, p1, z1, boxes_heights):
    """2.5-D: blocked if the ray is at or below a box's top where it crosses the box footprint."""
    for box, zb, h in boxes_heights:
        iv = _seg_box_interval(p0, p1, box)
        if iv is None:
            continue
        za = z0 + (z1 - z0) * iv[0]
        zb_ = z0 + (z1 - z0) * iv[1]
        if min(za, zb_) <= zb + h:
            return True
    return False


def ray_blocked_by_map(world, p0, z0, p1, z1):
    """CARLA ray cast against the static world; ground-type and vehicle hits do not count."""
    import carla
    a = carla.Location(x=float(p0[0]), y=float(p0[1]), z=float(z0))
    b = carla.Location(x=float(p1[0]), y=float(p1[1]), z=float(z1))
    L = a.distance(b)
    for hp in world.cast_ray(a, b):
        name = str(hp.label).split('.')[-1]
        if name in NON_BLOCKING:
            continue
        if hp.location.distance(a) < L - 0.8 and hp.location.distance(a) > 0.5:
            return True
    return False


def sight(observer, target, blockers, times, world=None, map_only=False):
    """
    Share of (time, target point, height) rays from observer's LiDAR to target that are blocked.
    Returns dict(share, share_boxes, share_map, n).
    """
    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    ox, oy, oz, oyaw = observer.state(times)
    tb = target.boxes(times)
    _, _, tz, _ = target.state(times)
    bl = [(b, b.boxes(times), b.state(times)[2]) for b in blockers]
    n = blk = blk_box = blk_map = 0
    for k in range(len(times)):
        p0 = (ox[k] + LIDAR_MOUNT_X * math.cos(oyaw[k]), oy[k] + LIDAR_MOUNT_X * math.sin(oyaw[k]))
        z0 = oz[k] + LIDAR_Z
        bh = []
        for b, bb, bz in bl:                       # cabin (full height, shorter) + body (full length, lower)
            cab = bb[k].copy()
            cab[3] *= b.cabin_l
            bh.append((cab, bz[k], b.height))
            bh.append((bb[k], bz[k], b.height * b.body_h))
        for p1 in _target_points(tb[k]):
            for h in TARGET_H + (0.95 * target.height,):     # roof rays over same-height occluders count (tau = 3)
                z1 = tz[k] + h
                n += 1
                by_box = (not map_only) and ray_blocked_by_boxes(p0, z0, p1, z1, bh)
                by_map = False
                if world is not None and not by_box:
                    by_map = ray_blocked_by_map(world, p0, z0, p1, z1)
                blk_box += by_box
                blk_map += by_map
                blk += by_box or by_map
    return {'share': blk / max(n, 1), 'share_boxes': blk_box / max(n, 1), 'share_map': blk_map / max(n, 1),
            'n': n}


# ---------------------------------------------------------------------------------------------- overlaps
def obb_overlap(a, b):
    """Separating-axis test for broadcastable (..., 5) boxes (copy of idc.geometry.obb_overlap; this module must
    import in the py3.7 `opencda` env without the opencood package)."""
    d = np.stack([b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]], axis=-1)
    axes = []
    for yaw in (a[..., 2], b[..., 2]):
        c, s = np.cos(yaw), np.sin(yaw)
        axes += [np.stack([c, s], -1), np.stack([-s, c], -1)]
    ua, ub = axes[:2], axes[2:]
    sep = np.zeros(np.broadcast_shapes(a.shape[:-1], b.shape[:-1]) if hasattr(np, 'broadcast_shapes')
                   else np.broadcast(a[..., 0], b[..., 0]).shape, dtype=bool)
    for u in axes:
        ra = a[..., 3] * np.abs((u * ua[0]).sum(-1)) + a[..., 4] * np.abs((u * ua[1]).sum(-1))
        rb = b[..., 3] * np.abs((u * ub[0]).sum(-1)) + b[..., 4] * np.abs((u * ub[1]).sum(-1))
        sep |= np.abs((d * u).sum(-1)) > ra + rb
    return ~sep


def swept_clear(role, others, times, margin=0.3, allow=()):
    """True if role's footprint (inflated by margin) never overlaps another role's at the same time."""
    a = role.boxes(times)
    a[:, 3:] += margin
    for o in others:
        if o is role or o.name in allow:
            continue
        b = o.boxes(times)
        if obb_overlap(a, b).any():
            return False
    return True


def min_distance(a, b, times):
    """Minimum centre distance between two roles over times."""
    xa, ya, _, _ = a.state(times)
    xb, yb, _, _ = b.state(times)
    return float(np.min(np.hypot(xa - xb, ya - yb)))


def max_distance(a, b, times):
    xa, ya, _, _ = a.state(times)
    xb, yb, _, _ = b.state(times)
    return float(np.max(np.hypot(xa - xb, ya - yb)))
