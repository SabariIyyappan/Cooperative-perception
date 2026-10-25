# -*- coding: utf-8 -*-
"""
Staged occlusion conflicts for the benchmark (runs in the `opencda` env, CARLA 0.9.12).

Scenario types (version 1, vehicles only; brief Section 4.1):
  S1 left_turn  ego turns left at a junction; an oncoming car goes straight across its path; an
                oncoming truck waiting near the junction can hide it
  S2 crossing   ego goes straight; a car on a crossing approach goes straight across its path; a parked
                truck near the corner can hide it
  S5 cut_in     multi-lane road: ego follows a lead truck; a car in the adjacent lane, hidden by the truck,
                changes into the gap

Roles move kinematically along map routes at sampled constant speeds (physics off, pose set every tick),
so timing is exact and the ego never reacts: whether a scene is critical comes from the sampled timing,
and the labeler decides which objects are IDC (anti-bias protocol, brief Section 4.7). Peers are sampled
from traffic positions (following the ego, behind the hazard, waiting at another approach, oncoming),
not placed to see the hazard. Background vehicles use the traffic manager away from the conflict zone.

Benign twin: identical seed and layout; the hazard decelerates and stops before the conflict zone.
"""

import math

import carla
import numpy as np

STEP = 0.5                     # route sampling [m]
OPV2V_CAR_BPS = ['vehicle.audi.a2', 'vehicle.audi.tt', 'vehicle.dodge.charger_police', 'vehicle.jeep.wrangler_rubicon',
                 'vehicle.chevrolet.impala', 'vehicle.mini.cooper_s', 'vehicle.audi.etron', 'vehicle.mercedes.coupe',
                 'vehicle.bmw.grandtourer', 'vehicle.toyota.prius', 'vehicle.citroen.c3', 'vehicle.ford.mustang',
                 'vehicle.tesla.model3', 'vehicle.lincoln.mkz_2017', 'vehicle.seat.leon', 'vehicle.nissan.patrol',
                 'vehicle.nissan.micra']
CAV_BP = 'vehicle.lincoln.mkz_2017'
OCCLUDER_BPS = ['vehicle.carlamotors.carlacola', 'vehicle.volkswagen.t2', 'vehicle.mercedes.sprinter']


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- routes
class Route(object):
    """Polyline of waypoint transforms every STEP metres with arc length s."""

    def __init__(self, transforms):
        self.tf = transforms
        xy = np.array([[t.location.x, t.location.y] for t in transforms])
        self.xy = xy
        self.z = np.array([t.location.z for t in transforms])
        self.yaw = np.array([t.rotation.yaw for t in transforms])
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.length = float(self.s[-1])

    def pose(self, s, lateral=0.0):
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.s, s, side='right') - 1)
        i = min(i, len(self.s) - 2)
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-6)
        x, y = self.xy[i] + f * (self.xy[i + 1] - self.xy[i])
        z = self.z[i] + f * (self.z[i + 1] - self.z[i])
        yaw = self.yaw[i] + f * wrap_deg(self.yaw[i + 1] - self.yaw[i])
        if lateral:
            r = math.radians(yaw)
            x, y = x - lateral * math.sin(r), y + lateral * math.cos(r)     # +lateral = right (CARLA y)
        return carla.Transform(carla.Location(x=float(x), y=float(y), z=float(z)),
                               carla.Rotation(yaw=float(yaw)))

    def project(self, xy):
        d = np.linalg.norm(self.xy - np.asarray(xy)[None], axis=1)
        return float(self.s[int(np.argmin(d))]), float(d.min())

    def as_list(self):
        return [[float(x), float(y)] for x, y in self.xy]


def walk(wp, length, forward=True):
    out = [wp]
    d = 0.0
    while d < length:
        nxt = wp.next(STEP) if forward else wp.previous(STEP)
        if not nxt:
            break
        wp = nxt[0]
        out.append(wp)
        d += STEP
    return out if forward else out[::-1]


def connection_wps(start_wp, end_wp):
    """Waypoints of one junction connecting lane from start to end."""
    out = [start_wp]
    wp = start_wp
    for _ in range(400):
        nxt = wp.next(STEP)
        if not nxt:
            break
        # stay on the connection: pick the successor closest to the end
        wp = min(nxt, key=lambda w: w.transform.location.distance(end_wp.transform.location))
        out.append(wp)
        if wp.transform.location.distance(end_wp.transform.location) < STEP or not wp.is_junction:
            break
    return out


def make_route(conn, before, after):
    """route = `before` metres of the incoming lane + junction connection + `after` metres beyond."""
    start, end = conn
    inc = walk(start, before, forward=False)[:-1]
    mid = connection_wps(start, end)
    out = walk(mid[-1], after, forward=True)[1:]
    return Route([w.transform for w in inc + mid + out])


def turn_of(conn):
    d = wrap_deg(conn[1].transform.rotation.yaw - conn[0].transform.rotation.yaw)
    if abs(d) < 30:
        return 'straight'
    return 'right' if d > 0 else 'left'        # CARLA yaw is clockwise from above


def polyline_crossing(a, b):
    """First crossing point of two (N,2) polylines, or None."""
    for i in range(len(a) - 1):
        p, r = a[i], a[i + 1] - a[i]
        q = b[:-1]
        s = b[1:] - b[:-1]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(den) > 1e-9
        qp = q - p
        t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, den, 1), -1)
        u = np.where(ok, (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / np.where(ok, den, 1), -1)
        hit = ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        if hit.any():
            return p + t[np.argmax(hit)] * r
    return None


def junction_pairs(cmap, kind):
    """
    Candidate (ego_conn, hazard_conn, conflict_xy) at every junction.
    kind 'crossing': both straight, approach headings 60-120 deg apart.
    kind 'left_turn': ego turns left, hazard goes straight from the opposite approach (150-210 deg apart).
    """
    seen, out = set(), []
    for wp in cmap.generate_waypoints(4.0):
        if not wp.is_junction:
            continue
        j = wp.get_junction()
        if j.id in seen:
            continue
        seen.add(j.id)
        conns = j.get_waypoints(carla.LaneType.Driving)
        for a in conns:
            for b in conns:
                if a is b or a[0].road_id == b[0].road_id:
                    continue
                ta, tb = turn_of(a), turn_of(b)
                dh = abs(wrap_deg(b[0].transform.rotation.yaw - a[0].transform.rotation.yaw))
                if kind == 'crossing' and not (ta == tb == 'straight' and 60 <= dh <= 120):
                    continue
                if kind == 'left_turn' and not (ta == 'left' and tb == 'straight' and dh >= 150):
                    continue
                pa = np.array([[w.transform.location.x, w.transform.location.y] for w in connection_wps(*a)])
                pb = np.array([[w.transform.location.x, w.transform.location.y] for w in connection_wps(*b)])
                c = polyline_crossing(pa, pb)
                if c is not None:
                    out.append((a, b, c, j.id))
    return out


def highway_pairs(cmap, min_straight=150.0):
    """(ego_wp, adjacent_wp) on multi-lane straight-ish roads, same direction, ego lane has a left/right neighbour."""
    out = []
    for wp in cmap.generate_waypoints(20.0):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        for side in ('left', 'right'):
            nb = wp.get_left_lane() if side == 'left' else wp.get_right_lane()
            if nb is None or nb.lane_type != carla.LaneType.Driving or nb.lane_id * wp.lane_id <= 0:
                continue
            ahead = walk(wp, min_straight)
            if len(ahead) * STEP < min_straight * 0.95 or any(w.is_junction for w in ahead):
                continue
            yaws = [w.transform.rotation.yaw for w in ahead]
            if max(abs(wrap_deg(y - yaws[0])) for y in yaws) > 15:
                continue
            out.append((wp, nb, side))
    return out


# ---------------------------------------------------------------- kinematic actors
class Kinematic(object):
    """
    Actor moved along a route: s(t) = s0 + v t for t >= t_start (stationary at s0 before), optional
    stop at s_stop with decel a_stop (benign twin), optional lateral shift profile (cut-in).
    """

    def __init__(self, world, bp, route, s0, v, t_start=0.0, s_stop=None, a_stop=3.0, lateral=None,
                 role='other'):
        self.route, self.s0, self.v, self.t_start = route, s0, v, t_start
        self.s_stop, self.a_stop, self.lateral, self.role = s_stop, a_stop, lateral, role
        self.actor = None
        for dz in (0.6, 1.5, 3.0):                   # spawn above the road; pose is set every tick anyway
            tf = route.pose(s0, self._lat(0.0))
            tf.location.z += dz
            self.actor = world.try_spawn_actor(bp, tf)
            if self.actor is not None:
                break
        if self.actor is not None:
            self.actor.set_simulate_physics(False)

    def _lat(self, t):
        return self.lateral(t) if self.lateral is not None else 0.0

    def state(self, t):
        """(s, speed m/s) at time t."""
        if t < self.t_start or self.v <= 0:
            return self.s0, 0.0
        dt = t - self.t_start
        s = self.s0 + self.v * dt
        if self.s_stop is not None:
            s_brake = self.s_stop - self.v ** 2 / (2 * self.a_stop)
            if s >= s_brake:
                t_b = self.t_start + (s_brake - self.s0) / self.v
                tau = t - t_b
                v = max(self.v - self.a_stop * tau, 0.0)
                s = min(s_brake + self.v * tau - 0.5 * self.a_stop * tau ** 2, self.s_stop) if v > 0 else self.s_stop
                return s, v
        return s, self.v

    def target(self, t):
        """(transform, speed m/s) at time t; applied by the caller in one synchronous batch per tick."""
        s, v = self.state(t)
        tf = self.route.pose(s, self._lat(t))
        if self.lateral is not None:                 # heading follows the lateral motion
            dl = (self._lat(t + 0.05) - self._lat(t - 0.05)) / 0.1
            tf.rotation.yaw += math.degrees(math.atan2(dl, max(v, 0.1)))
        return tf, v


# ---------------------------------------------------------------- scenario sampling
def sample_params(rng, ranges):
    out = {}
    for k, v in ranges.items():
        if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[k] = rng.uniform(v[0], v[1]) if isinstance(v[0], float) or isinstance(v[1], float) \
                else rng.randint(v[0], v[1])
        else:
            out[k] = v
    return out
