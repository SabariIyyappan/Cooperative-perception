# -*- coding: utf-8 -*-
"""
Constructive scene builder (brief §4.2), one scene per call. Runs in the `opencda` env against CARLA 0.9.12.

A scene is built backwards from a chosen conflict:
  1. site      a junction connection pair or a multi-lane straight that supports the template (templates/<code>.yaml)
  2. timing    speeds are sampled and start positions solved so ego and conflict vehicle V reach the conflict point
               at T_CONF (+ offset); every role is a planned trajectory (plan.Motion on a map route)
  3. occluder  candidates (parked, stopped, moving, hidden-follower leader) are scored by the share of ego->V LiDAR
               rays they block over the critical window (plan.sight, 2.5-D boxes + CARLA ray casting); the best is
               kept if it reaches occluder_block_share. O-GE templates need the map itself to block
  4. peers     sole peer = a traffic-position candidate with a clear sight line to V; other peers must not see V;
               all within comm range of the ego. Optionally the occluder itself is a connected car
  5. variant   C1 as built; C2 adds a second clear-sight peer; C3 removes the occluder; C4 shifts V's timing (or,
               for cut-ins, its gap) beyond the PET bound; C5 makes V abandon the manoeuvre
  6. record    idc_bench.recorder.Recorder with the v3 LiDAR (construct.env.setup), background traffic near the ego
               away from scripted paths, metadata per brief §4.6
The layout depends only on (template, layout seed), so every condition of a matched set shares it. Acceptance
(labels == target condition) is checked afterwards by construct/accept.py.

Usage:
  python opencood/tools/idc_v3/construct/build.py --template X1 --layout_seed 1001 --condition C1 \
      --matched_set 1 --out_root ../data/idc_v3/staging
Exit codes: 0 recorded, 3 no feasible layout, 4 condition not applicable to the template, 5 no suitable peer,
6 no second clear-sight peer for C2 in this layout (final for the matched set), 1 error.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env import setup, spawn_background_near, v3_config  # noqa: E402
from plan import Motion, Role, sight, swept_clear, max_distance  # noqa: E402

recorder_mod, generate, scenarios = setup()
import carla  # noqa: E402

T_CONF = 11.0                 # warm-up 3 s + 8 s before the conflict (as idc_bench)
T_END = 13.0
WIN = np.arange(T_CONF - 4.0, T_CONF - 1.5 + 1e-6, 0.25)       # critical window (sight-line tests)
ALL_T = np.arange(0.0, T_END + 1e-6, 0.25)
OCC_WIN = np.arange(T_CONF - 4.0, T_CONF - 2.25 + 1e-6, 0.25)   # occluder scoring: C1 needs >= 1.5 s hidden once V is within the 4 s horizon
COMM_WIN = np.arange(T_CONF - 4.5, T_CONF - 1.0 + 1e-6, 0.25)   # peers must be in comm range here
OCC_BPS = ['vehicle.nissan.patrol', 'vehicle.jeep.wrangler_rubicon']
CAV_BP = generate.CAV_BP
POOL = generate.OPV2V_CAR_BPS
CFG = v3_config()
COMM = CFG['comm_range']


class NoLayout(Exception):
    pass


class NotApplicable(Exception):
    pass


class NoPeer(Exception):
    pass


class NoSecondPeer(Exception):
    pass


# ---------------------------------------------------------------------------------------------- helpers
_EXT = {}


def extent(world, bp_name):
    """(half length, half width, height) of a blueprint, measured once by spawning it."""
    if bp_name in _EXT:
        return _EXT[bp_name]
    bp = world.get_blueprint_library().find(bp_name)
    for p in world.get_map().get_spawn_points()[::7]:
        a = world.try_spawn_actor(bp, carla.Transform(p.location + carla.Location(z=200.0), p.rotation))
        if a is not None:
            e = a.bounding_box.extent
            _EXT[bp_name] = (float(e.x), float(e.y), float(2 * e.z))
            a.destroy()
            return _EXT[bp_name]
    _EXT[bp_name] = (2.3, 1.0, 1.5)
    return _EXT[bp_name]


def lane_route(wp, back, fwd):
    """Route along one lane: `back` metres before wp and `fwd` metres after."""
    b = scenarios.walk(wp, back, forward=False)
    f = scenarios.walk(wp, fwd, forward=True)
    return scenarios.Route([w.transform for w in b[:-1] + f])


def static_route(tf):
    """Two-point route for a stationary actor at transform tf."""
    r = math.radians(tf.rotation.yaw)
    tf2 = carla.Transform(carla.Location(x=tf.location.x + 0.5 * math.cos(r), y=tf.location.y + 0.5 * math.sin(r),
                                         z=tf.location.z), tf.rotation)
    return scenarios.Route([tf, tf2])


def xy(wp):
    return np.array([wp.transform.location.x, wp.transform.location.y])


def signed_lat(from_wp, to_xy):
    """Lateral offset of point to_xy in from_wp's frame (+ = right, CARLA y)."""
    r = math.radians(from_wp.transform.rotation.yaw)
    d = np.asarray(to_xy) - xy(from_wp)
    return float(-d[0] * math.sin(r) + d[1] * math.cos(r))


def stop_motion(m, s_stop, decel=3.0):
    """Constant-speed motion that brakes at `decel` to stand still at arc length s_stop (benign C5)."""
    v = float(m.kv[0])
    if v <= 0:
        return m
    s_brake = s_stop - v * v / (2 * decel)
    # time when the original motion reaches s_brake
    t_b = m.kt[0] + (s_brake - m.s0) / v
    t_s = t_b + v / decel
    return Motion(m.s0, [(m.kt[0], v), (t_b, v), (t_s, 0.0), (t_s + 100.0, 0.0)], m.lat0, m.lat_moves)


def sample(rng, spec, key):
    a, b = spec[key]
    return rng.uniform(a, b) if isinstance(a, float) or isinstance(b, float) else rng.randint(a, b)


def neighbours(wp, same_dir=True, types=(carla.LaneType.Driving,)):
    out = []
    for side, nb in (('left', wp.get_left_lane()), ('right', wp.get_right_lane())):
        if nb is None or nb.lane_type not in types:
            continue
        if same_dir and nb.lane_id * wp.lane_id <= 0:
            continue
        out.append((side, nb))
    return out


def block_target(spec):
    """Planned blocked share an occluder must reach (template override, else v3_config)."""
    return spec.get('occluder_block_share', CFG['occluder_block_share'])


def conflict_bp(rng, spec):
    """Blueprint of the conflict vehicle: template list (e.g. small cars for hidden followers) or the OPV2V pool."""
    return rng.choice(spec.get('conflict_bps') or [p for p in POOL if p not in OCC_BPS and p != CAV_BP])


# ---------------------------------------------------------------------------------------------- sites
def junction_sites(cmap, kind):
    """(ego_conn, v_conn, conflict_xy, jid, extra) for crossing, left_turn, follower_left, right_merge."""
    if kind in ('crossing', 'left_turn'):
        return [(a, b, c, j, {}) for a, b, c, j in scenarios.junction_pairs(cmap, kind)]
    def lane_key(w, forward):
        n = w.next(3.0) if forward else w.previous(3.0)
        return (n[0].road_id, n[0].lane_id) if n else None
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
            if scenarios.turn_of(a) != 'straight':
                continue
            pa = np.array([[w.transform.location.x, w.transform.location.y] for w in scenarios.connection_wps(*a)])
            for b in conns:
                if b is a or b[0].road_id == a[0].road_id:
                    continue
                tb = scenarios.turn_of(b)
                dh = abs(scenarios.wrap_deg(b[0].transform.rotation.yaw - a[0].transform.rotation.yaw))
                if kind == 'follower_left' and tb == 'left' and dh >= 150:
                    pb = np.array([[w.transform.location.x, w.transform.location.y]
                                   for w in scenarios.connection_wps(*b)])
                    c = scenarios.polyline_crossing(pa, pb)
                    # the leader enters from V's approach lane and goes straight or right (not across the ego)
                    lead = [x for x in conns if x is not b and lane_key(x[0], False) == lane_key(b[0], False) and
                            scenarios.turn_of(x) in ('straight', 'right')]
                    if c is not None and lead:
                        out.append((a, b, c, j.id, {'lead_conn': lead[0]}))
                if kind == 'right_merge' and tb == 'right' and lane_key(b[1], True) == lane_key(a[1], True):
                    out.append((a, b, xy(b[1]), j.id, {}))
    return out


def straight_sites(cmap, n_lanes, back, fwd=60.0):
    """(ego_wp, [lane wps in order away from the ego], side) on straight multi-lane roads; lanes exist along the
    ego lane from `back` metres before to `fwd` metres after ego_wp and no junction within 80 m before / fwd after."""
    out = []
    for wp in cmap.generate_waypoints(15.0):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        for side in ('left', 'right'):
            lanes, cur = [], wp
            for _ in range(n_lanes - 1):
                nb = cur.get_left_lane() if side == 'left' else cur.get_right_lane()
                if nb is None or nb.lane_type != carla.LaneType.Driving or nb.lane_id * wp.lane_id <= 0:
                    break
                lanes.append(nb)
                cur = nb
            if len(lanes) != n_lanes - 1:
                continue
            ahead = scenarios.walk(wp, fwd)
            behind = scenarios.walk(wp, 80.0, forward=False)
            if len(ahead) * scenarios.STEP < fwd * 0.95 or len(behind) * scenarios.STEP < 76.0:
                continue
            if any(w.is_junction for w in ahead + behind):
                continue
            yaws = [w.transform.rotation.yaw for w in ahead + behind]
            if max(abs(scenarios.wrap_deg(y - yaws[0])) for y in yaws) > 12:
                continue
            ok = True
            for w in scenarios.walk(wp, back, forward=False)[::20]:     # neighbours along the approach
                c2 = w
                for _ in range(n_lanes - 1):
                    c2 = c2.get_left_lane() if side == 'left' else c2.get_right_lane()
                    if c2 is None or c2.lane_type != carla.LaneType.Driving:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                out.append((wp, lanes, side))
    return out


# ---------------------------------------------------------------------------------------------- layout
class Layout(object):
    def __init__(self, code, spec):
        self.code, self.spec = code, spec
        self.ego = self.v = None
        self.occluders = []          # chosen occluder roles
        self.peer_cands = []         # candidate peer roles (name, kind=peer, tag=mode)
        self.blockers_fixed = []     # roles that are always present (besides ego, V, occluders, peers)
        self.conflict_xy = None
        self.site = {}
        self.params = {}
        self.v_c4 = None             # conflict motion for C4
        self.v_c5 = None             # conflict motion for C5
        self.map_occluder = False
        self.occ_share = None

    def scripted(self):
        return [self.ego, self.v] + self.occluders + self.blockers_fixed


def junction_layout(world, rng, code, spec):
    cmap = world.get_map()
    sites = junction_sites(cmap, spec['site'])
    rng.shuffle(sites)
    if not sites:
        raise NoLayout('no %s site in %s' % (spec['site'], cmap.name))
    ext_cav = extent(world, CAV_BP)
    for a, b, conf, jid, extra in sites[:40]:
        L = Layout(code, spec)
        ve, vh = sample(rng, spec, 'ego_speed'), sample(rng, spec, 'conflict_speed')
        off = sample(rng, spec, 'offset_s')
        t_v = T_CONF + off
        pad = 6.0                                          # C4 shift room (s)
        ego_route = scenarios.make_route(a, before=ve * (T_CONF + 1) + 30.0, after=50.0)
        v_route = scenarios.make_route(b, before=vh * (t_v + pad) + 40.0, after=50.0)
        se_c, de = ego_route.project(conf)
        sv_c, dv = v_route.project(conf)
        if de > 1.0 or dv > 1.0:
            continue
        # the ego's / V's centre reaches the conflict point at T_CONF / t_v
        L.ego = Role('ego', 'ego', ego_route, Motion.const(se_c - ve * T_CONF, ve), *ext_cav, bp=CAV_BP, cav=True)
        v_bp = conflict_bp(rng, spec)
        L.v = Role('conflict', 'conflict', v_route, Motion.const(sv_c - vh * t_v, vh), *extent(world, v_bp), bp=v_bp)
        if L.ego.motion.s(np.array([0.0]))[0] < 0 or L.v.motion.s(np.array([0.0]))[0] < 0:
            continue
        sv_entry, _ = v_route.project(xy(b[0]))
        L.conflict_xy = [float(conf[0]), float(conf[1])]
        L.site = {'junction_id': int(jid), 'ego_conn': [a[0].road_id, a[0].lane_id], 'v_conn': [b[0].road_id,
                  b[0].lane_id], 'town': cmap.name.split('/')[-1]}
        L.params = {'ego_speed': ve, 'conflict_speed': vh, 'offset_s': off}
        # C4: V arrives pet_s + 1.5..2.5 s later; C5: V stops before entering the junction
        d4 = CFG['pet_s'] + rng.uniform(1.5, 2.5)
        L.params['c4_shift_s'] = d4
        L.v_c4 = L.v.motion.shifted(dt=d4)
        L.v_c5 = stop_motion(L.v.motion, sv_entry - 3.0)
        # occluder
        if not choose_junction_occluder(world, rng, L, a, b, extra):
            continue
        add_junction_peers(world, rng, L, a, b, sv_entry)
        return L
    raise NoLayout('no %s layout reached the occlusion target' % code)


def occ_role(world, rng, name, tf, kind, v=0.0, route=None, motion=None):
    bp = rng.choice(OCC_BPS)
    hl, hw, h = extent(world, bp)
    route = route or static_route(tf)
    return Role(name, 'occluder', route, motion or Motion.const(0.0, v), hl, hw, h, bp=bp, tag=kind)


def best_occluder(world, L, cands, need_map=False):
    """
    Pick the candidate occluder group (list of roles) that blocks the most ego->V rays over OCC_WIN; paths must stay
    clear. The vehicles must do a real part of the work (box share >= 0.4) and the map alone must leave V mostly
    visible (<= 0.6), so that removing the occluders (C3) makes V visible.
    """
    target = block_target(L.spec)
    s_map = sight(L.ego, L.v, [], OCC_WIN, world=world, map_only=True)['share']
    L.params['map_only_share'] = s_map
    if s_map > 0.6:
        return None
    scored = []
    for grp in cands:
        if not all(swept_clear(c, [L.ego, L.v] + L.blockers_fixed, ALL_T) for c in grp):
            continue
        if any(not swept_clear(a, [b], ALL_T, margin=0.2) for i, a in enumerate(grp) for b in grp[i + 1:]):
            continue
        scored.append((sight(L.ego, L.v, grp + L.blockers_fixed, OCC_WIN)['share'], grp))
    scored.sort(key=lambda x: -x[0])
    for share_box, grp in scored[:3]:
        if share_box < 0.4:
            break
        tot = sight(L.ego, L.v, grp + L.blockers_fixed, OCC_WIN, world=world)
        if tot['share'] >= target:
            L.occ_share = tot
            return grp
    return None


def choose_junction_occluder(world, rng, L, a, b, extra):
    kinds = L.spec['occluder']
    if kinds == ['O-GE']:
        s = sight(L.ego, L.v, [], OCC_WIN, world=world, map_only=True)
        L.map_occluder, L.occ_share = True, s
        return s['share'] >= CFG['map_block_share']
    if kinds == ['O-HF']:                                   # T2: V follows an oncoming car that goes straight
        lead = extra['lead_conn']
        vh = L.params['conflict_speed']
        gap = sample(rng, L.spec, 'follower_gap_m')
        bp = rng.choice(OCC_BPS)
        hl, hw, h = extent(world, bp)
        o_route = scenarios.make_route(lead, before=vh * (T_CONF + 8) + 40.0, after=60.0)
        # O's centre is (gap + V half length + O half length) ahead of V along the shared approach lane
        sv_entry, _ = L.v.route.project(xy(b[0]))
        so_entry, _ = o_route.project(xy(lead[0]))
        ahead = gap + L.v.hl + hl
        m = L.v.motion
        # V rides towards the outer edge of its lane (+ = right, away from the oncoming ego) and O towards the
        # centre line, until 1 s before V enters the junction (normal in-lane positions; V's flank stays behind O)
        off = sample(rng, L.spec, 'lane_offset_m')
        t_entry = T_CONF + L.params['offset_s'] - (L.v.route.project(L.conflict_xy)[0] - sv_entry) / vh
        L.v.motion = Motion(m.s0, list(zip(m.kt, m.kv)), off, [(t_entry - 1.0, 1.0, off, 0.0)])
        L.v_c4 = L.v.motion.shifted(dt=L.params['c4_shift_s'])
        L.v_c5 = stop_motion(L.v.motion, sv_entry - 3.0)
        o = Role('occluder', 'occluder', o_route, Motion(m.s0 - sv_entry + so_entry + ahead,
                                                         list(zip(m.kt, m.kv)), -0.3,
                                                         [(t_entry - 1.5, 1.0, -0.3, 0.0)]), hl, hw, h, bp=bp,
                 tag='O-HF')
        L.params.update({'follower_gap_m': gap, 'lane_offset_m': off})
        s = sight(L.ego, L.v, [o], OCC_WIN, world=world)
        if s['share'] >= block_target(L.spec) and swept_clear(o, [L.ego, L.v], ALL_T):
            L.occluders, L.occ_share = [o], s
            return True
        return False
    cands = []
    back_lo, back_hi = L.spec['occluder_back_m']
    kind = 'O-ST' if 'O-ST' in kinds else 'O-PK'
    types = (carla.LaneType.Driving, carla.LaneType.Parking, carla.LaneType.Shoulder)
    for conn, who in ((b, 'v_approach'), (a, 'ego_approach')):
        if kind == 'O-ST' and who == 'ego_approach':
            continue
        for d in np.linspace(back_lo, back_hi, 7):
            if d >= 0:
                p = conn[0].previous(max(d, 0.5))
                base = p[0] if p else None
            else:
                nx = conn[0].next(-d)
                base = nx[0] if nx else None
            if base is None:
                continue
            for side, nb in neighbours(base, same_dir=False, types=types):
                if kind == 'O-ST' and (nb.lane_type != carla.LaneType.Driving or nb.lane_id * base.lane_id <= 0):
                    continue                                # a stopped car waits in a same-direction lane
                for n in (1, 2, 3):                         # a row of parked / queued cars back from `nb`
                    grp, w = [], nb
                    for i in range(n):
                        r = occ_role(world, rng, 'occluder%d' % i, w.transform, kind)
                        grp.append(r)
                        nxt = w.previous(2 * r.hl + rng.uniform(0.6, 1.2)) if nb.lane_id * base.lane_id > 0 \
                            else w.next(2 * r.hl + rng.uniform(0.6, 1.2))
                        if not nxt:
                            break
                        w = nxt[0]
                    if len(grp) == n:
                        cands.append(grp)
    rng.shuffle(cands)
    best = best_occluder(world, L, cands[:60])
    if best is None and 'O-GE' in kinds:                    # M1: corner geometry alone may hide V
        s = sight(L.ego, L.v, [], OCC_WIN, world=world, map_only=True)
        if s['share'] >= CFG['map_block_share']:
            L.map_occluder, L.occ_share = True, s
            return True
    if best is None:
        return False
    L.occluders = best
    return True


def add_junction_peers(world, rng, L, a, b, sv_entry):
    """Candidate peers in traffic positions around the junction (selection happens per variant)."""
    ve, vh = L.params['ego_speed'], L.params['conflict_speed']
    ext = extent(world, CAV_BP)
    cands = []
    for k in range(3):
        gap = rng.uniform(6.0, 14.0) + 2 * ext[0] + 7.0 * k
        cands.append(Role('peer_behind_conflict%d' % k, 'peer', L.v.route, L.v.motion.shifted(ds=-gap), *ext,
                          bp=CAV_BP, cav=True, tag='behind_conflict'))
        cands.append(Role('peer_follow_ego%d' % k, 'peer', L.ego.route, L.ego.motion.shifted(ds=-gap), *ext,
                          bp=CAV_BP, cav=True, tag='follow_ego'))
    # behind V in the neighbouring same-direction lane (if V's approach has one)
    entry_prev = b[0].previous(5.0)
    if entry_prev:
        for side, nb in neighbours(entry_prev[0]):
            r_nb = lane_route(nb, vh * (T_CONF + 8) + 40.0, 30.0)
            s_nb = r_nb.project(xy(nb))[0]
            for k in range(2):
                gap = rng.uniform(6.0, 16.0) + 6.0 * k
                m = L.v.motion
                s_v_entry_prev = L.v.route.project(xy(entry_prev[0]))[0]
                cands.append(Role('peer_behind_conflict_adj%s%d' % (side, k), 'peer', r_nb,
                                  Motion(m.s0 - s_v_entry_prev + s_nb - gap, list(zip(m.kt, m.kv))), *ext, bp=CAV_BP,
                                  cav=True, tag='behind_conflict_adjacent'))
    # moving toward the junction on the far side of V's road (facing V), stopping at the line
    nx = b[1].next(5.0)
    if nx:
        opp = nx[0].get_left_lane()
        if opp is not None and opp.lane_id * nx[0].lane_id < 0 and opp.lane_type == carla.LaneType.Driving:
            r_in = lane_route(opp, 150.0, 2.0)             # this lane flows towards the junction (next() = traffic)
            vv = rng.uniform(5.0, 9.0)
            s_line = r_in.length - 4.0
            t_arrive = T_CONF - rng.uniform(0.0, 2.0)
            cands.append(Role('peer_cross_far_moving', 'peer', r_in,
                              stop_motion(Motion.const(s_line - vv * t_arrive, vv), s_line), *ext, bp=CAV_BP, cav=True,
                              tag='cross_far_moving'))
    # waiting at the junction's other approaches (queue), facing the junction
    jn = cmap_junction = None
    try:
        cmap_junction = world.get_map().get_waypoint(carla.Location(x=float(L.conflict_xy[0]),
                                                                    y=float(L.conflict_xy[1]))).get_junction()
    except Exception:
        cmap_junction = None
    if cmap_junction is not None:
        used = {(a[0].previous(3.0)[0].road_id if a[0].previous(3.0) else None),
                (b[0].previous(3.0)[0].road_id if b[0].previous(3.0) else None)}
        for c in cmap_junction.get_waypoints(carla.LaneType.Driving):
            pr = c[0].previous(rng.uniform(3.0, 10.0))
            if not pr or pr[0].road_id in used:
                continue
            used.add(pr[0].road_id)
            cands.append(Role('peer_queue_%d' % pr[0].road_id, 'peer', static_route(pr[0].transform),
                              Motion.const(0.0, 0.0), *ext, bp=CAV_BP, cav=True, tag='queue'))
    # waiting at the far side of V's road (facing V) and at the ego's opposite approach, stopped at the line
    for conn, tag in ((b, 'cross_far'), (a, 'oncoming_ego')):
        nx = conn[1].next(5.0)                              # step onto the exit road (junction lanes have no neighbours)
        if not nx:
            continue
        wp_exit = nx[0]
        opp = wp_exit.get_left_lane()
        if opp is None or opp.lane_id * wp_exit.lane_id > 0 or opp.lane_type != carla.LaneType.Driving:
            continue
        for d in (5.0, 12.0):
            back = opp.previous(d)                          # this lane flows towards the junction: back = away
            if back:
                cands.append(Role('peer_' + tag + str(int(d)), 'peer', static_route(back[0].transform),
                                  Motion.const(0.0, 0.0), *ext, bp=CAV_BP, cav=True, tag=tag))
    L.peer_cands = cands


def straight_layout(world, rng, code, spec):
    cmap = world.get_map()
    n_lanes = 3 if spec['site'] == 'straight3' else 2
    ve = sample(rng, spec, 'ego_speed')
    sites = straight_sites(cmap, n_lanes, back=ve * T_CONF + 30.0)
    rng.shuffle(sites)
    if not sites:
        raise NoLayout('no %s site in %s' % (spec['site'], cmap.name))
    ext_cav = extent(world, CAV_BP)
    for wp, lanes, side in sites[:30]:
        L = Layout(code, spec)
        back, fwd = ve * (T_CONF + 2) + 60.0, 90.0
        ego_route = lane_route(wp, back, fwd)
        se_c, _ = ego_route.project(xy(wp))
        L.ego = Role('ego', 'ego', ego_route, Motion.const(se_c - ve * T_CONF, ve), *ext_cav, bp=CAV_BP, cav=True)
        if L.ego.motion.s(np.array([0.0]))[0] < 0:
            continue
        routes = [lane_route(n, back + 40, fwd + 40) for n in lanes]
        lat = [signed_lat(n, xy(wp)) for n in lanes]        # offset from each lane to the ego lane (+ right)
        L.conflict_xy = [float(xy(wp)[0]), float(xy(wp)[1])]
        L.site = {'road_id': wp.road_id, 'lane_id': wp.lane_id, 'side': side, 'n_lanes': n_lanes,
                  'town': cmap.name.split('/')[-1]}
        L.params = {'ego_speed': ve}
        ok = {'L1': build_L, 'L2': build_L, 'R1': build_R1, 'P1': build_P1}[code](world, rng, L, wp, lanes, routes,
                                                                                    lat, se_c)
        if not ok:
            continue
        add_straight_peers(world, rng, L, lanes, routes, se_c)
        return L
    raise NoLayout('no %s layout reached the occlusion target' % code)


def _s_on(route, xy_):
    return route.project(xy_)[0]


def build_L(world, rng, L, wp, lanes, routes, lat, se_c):
    """L1 (3 lanes, V two lanes over) / L2 (2 lanes): V cuts into the ego lane gap metres ahead of the ego."""
    spec = L.spec
    ve = L.params['ego_speed']
    vh = ve - sample(rng, spec, 'conflict_slower')
    gap = sample(rng, spec, 'cut_gap_m')
    t_lc = sample(rng, spec, 'lane_change_s')
    k = len(lanes) - 1                                       # V's lane index (last lane)
    v_route = routes[k]
    v_bp = conflict_bp(rng, spec)
    hl, hw, h = extent(world, v_bp)
    # V enters the ego lane at t_c = T_CONF - gap / ve, `gap` ahead of the ego (bumper to bumper), so the ego reaches
    # V's entry point at T_CONF (the conflict time)
    s_ego_c_on_v = _s_on(v_route, xy(wp))
    t_c = T_CONF - gap / ve
    sv_c = (s_ego_c_on_v - ve * (T_CONF - t_c)) + gap + L.ego.hl + hl + vh * (T_CONF - t_c)   # V centre at T_CONF
    t0 = t_c - t_lc / 2.0
    away = -math.copysign(1.0, lat[k])                      # lateral direction away from the ego lane
    off = sample(rng, spec, 'lane_offset_m') * away if 'lane_offset_m' in spec else 0.0
    L.v = Role('conflict', 'conflict', v_route, Motion.const(sv_c - vh * T_CONF, vh, off,
                                                             [(t0, t_lc, off, lat[k])]), hl, hw, h, bp=v_bp)
    L.params['lane_offset_m'] = off
    L.params.update({'conflict_speed': vh, 'cut_gap_m': gap, 'lane_change_s': t_lc, 'cut_in_t': t_c})
    # occluder on the ego->V sight line
    #   L1: O in the middle lane; its lead over the ego is V's lead x (O lane offset / V lane offset), and its speed
    #       keeps that ratio while the ego closes in (vo = ve - frac (ve - vh))
    #   L2: O tails V in V's lane (the ego looks along the lane pair, O covers V)
    o_route = routes[0]
    s_e_on_o = _s_on(o_route, xy(wp))
    bp = rng.choice(OCC_BPS)
    ohl, ohw, oh = extent(world, bp)
    if spec['code'] == 'L1':
        frac = abs(lat[0]) / max(abs(lat[k]), 1e-6)
        lead_v = sv_c - s_ego_c_on_v
        o_speed = ve - frac * (ve - vh)
        so_c = s_e_on_o + frac * lead_v
    else:
        tg = sample(rng, spec, 'tail_gap_m')
        o_speed = vh
        so_c = sv_c - hl - tg - ohl
        L.params['tail_gap_m'] = tg
    o_lat = -0.3 * away if spec['code'] == 'L2' else 0.0
    o = Role('occluder', 'occluder', o_route, Motion.const(so_c - o_speed * T_CONF, o_speed, o_lat), ohl, ohw, oh,
             bp=bp, tag='O-AJ')
    s = sight(L.ego, L.v, [o], OCC_WIN, world=world)
    if s['share'] < block_target(L.spec) or not swept_clear(o, [L.ego, L.v], ALL_T):
        return False
    L.occluders, L.occ_share = [o], s
    L.params['occluder_speed'] = o_speed
    # C4: V cuts in with a gap beyond the PET bound; C5: V stays in its lane
    ds = ve * (CFG['pet_s'] + rng.uniform(1.5, 2.5))
    L.params['c4_shift_m'] = ds
    L.v_c4 = L.v.motion.shifted(ds=ds)
    L.v_c5 = Motion.const(L.v.motion.s0, vh, off)
    return True


def build_R1(world, rng, L, wp, lanes, routes, lat, se_c):
    """Lead car O ahead of the ego changes lane away and reveals V stopped in the ego lane."""
    spec = L.spec
    ve = L.params['ego_speed']
    hw_s = sample(rng, spec, 'lead_headway_s')
    t_lc = sample(rng, spec, 'lane_change_s')
    v_bp = conflict_bp(rng, spec)
    hl, hw, h = extent(world, v_bp)
    # ego front reaches V's rear at T_CONF
    sv = se_c + L.ego.hl + hl
    L.v = Role('conflict', 'conflict', L.ego.route, Motion.const(sv, 0.0), hl, hw, h, bp=v_bp)
    bp = rng.choice(OCC_BPS)
    ohl, ohw, oh = extent(world, bp)
    gap = hw_s * ve
    so0 = L.ego.motion.s0 + L.ego.hl + gap + ohl            # O's centre ahead of the ego at t = 0
    t_hit = T_CONF - gap / ve                                # when O would reach V
    t0 = t_hit - 0.3 - t_lc
    o = Role('occluder', 'occluder', L.ego.route, Motion.const(so0, ve, 0.0, [(t0, t_lc, 0.0, -lat[0])]),
             ohl, ohw, oh, bp=bp, tag='O-LD')
    s = sight(L.ego, L.v, [o], np.arange(T_CONF - 4.0, t0 + 0.5, 0.25), world=world)
    if s['share'] < block_target(L.spec) or not swept_clear(o, [L.ego, L.v], ALL_T):
        return False
    L.occluders, L.occ_share = [o], s
    L.params.update({'lead_headway_s': hw_s, 'lane_change_s': t_lc, 'reveal_t': t0 + t_lc / 2})
    L.v_c5 = Motion(sv, [(0.0, 0.0), (4.0, 0.0), (7.0, ve * 1.1)])          # V drives off before the ego arrives
    return True


def build_P1(world, rng, L, wp, lanes, routes, lat, se_c):
    """V parked in the next lane (used as parking) behind... ahead of a row of parked cars pulls into the ego lane."""
    spec = L.spec
    ve = L.params['ego_speed']
    vh = sample(rng, spec, 'conflict_speed')
    t_p = sample(rng, spec, 'pull_s')
    pgap = sample(rng, spec, 'pull_gap_m')
    p_route = routes[0]
    v_bp = conflict_bp(rng, spec)
    hl, hw, h = extent(world, v_bp)
    # V is fully in the ego lane at t_in = T_CONF - pgap / ve with its rear pgap ahead of the ego's front, so the ego
    # reaches V's entry point at T_CONF
    s_e_on_p = _s_on(p_route, xy(wp))
    t_in = T_CONF - pgap / ve
    t0 = t_in - t_p
    # V accelerates from 0 to vh over the pull-out; distance covered = vh * t_p / 2
    sv_end = s_e_on_p - ve * (T_CONF - t_in) + L.ego.hl + pgap + hl
    sv_park = sv_end - vh * t_p / 2.0
    away = -math.copysign(1.0, lat[0])                      # towards the curb (away from the ego lane)
    off = sample(rng, spec, 'lane_offset_m') * away
    L.v = Role('conflict', 'conflict', p_route, Motion(sv_park, [(t0, 0.0), (t_in, vh)], off,
                                                       [(t0, t_p, off, lat[0])]), hl, hw, h, bp=v_bp)
    L.params['lane_offset_m'] = off
    L.params.update({'conflict_speed': vh, 'pull_s': t_p, 'pull_gap_m': pgap})
    # parked row behind V in the same lane (between the ego and V)
    row, s = [], sv_park - hl
    for i in range(rng.randint(3, 4)):
        bp = rng.choice(OCC_BPS)
        ohl, ohw, oh = extent(world, bp)
        s -= sample(rng, spec, 'row_gap_m') + ohl
        row.append(Role('occluder%d' % i, 'occluder', p_route, Motion.const(s, 0.0, -0.2 * away), ohl, ohw, oh,
                        bp=bp, tag='O-PK'))
        s -= ohl
    sh = sight(L.ego, L.v, row, np.arange(T_CONF - 4.0, t0 + 0.6, 0.25), world=world)
    if sh['share'] < block_target(L.spec) or not all(swept_clear(r, [L.ego, L.v], ALL_T) for r in row):
        return False
    L.occluders, L.occ_share = row, sh
    # C4: V pulls out after the ego has passed; C5: V stays parked
    d4 = CFG['pet_s'] + rng.uniform(2.0, 3.0)
    L.params['c4_shift_s'] = d4
    L.v_c4 = L.v.motion.shifted(dt=d4)
    L.v_c5 = Motion.const(sv_park, 0.0, off)
    return True


def add_straight_peers(world, rng, L, lanes, routes, se_c):
    ve = L.params['ego_speed']
    ext = extent(world, CAV_BP)
    vx, vy, _, _ = L.v.state(np.array([T_CONF]))
    v_xy = [float(vx[0]), float(vy[0])]                     # V at the conflict time
    far = routes[-1] if L.code != 'P1' else routes[0]
    cands = []
    for k in range(3):
        gap = rng.uniform(10.0, 25.0) + 2 * ext[0] + 8.0 * k
        cands.append(Role('peer_follow_ego%d' % k, 'peer', L.ego.route, L.ego.motion.shifted(ds=-gap), *ext,
                          bp=CAV_BP, cav=True, tag='follow_ego'))
        for r, tag in ((far, 'ahead_adjacent'), (L.ego.route, 'ahead_ego')):
            s_a = r.project(v_xy)[0] + rng.uniform(12.0, 30.0) + 8.0 * k
            cands.append(Role('peer_%s%d' % (tag, k), 'peer', r, Motion.const(s_a - ve * T_CONF, ve), *ext,
                              bp=CAV_BP, cav=True, tag=tag))
    L.peer_cands = cands


# ---------------------------------------------------------------------------------------------- variants
def peer_sees(world, L, p, blockers):
    return 1.0 - sight(p, L.v, blockers, WIN, world=world)['share']


def select_peers(world, rng, L, cond, connected_occ, n_other, vtry=0):
    """
    Sole peer with a clear sight line to V, plus a second sighted peer for C2; other peers that do not see V.
    The pool order depends only on the layout (rng), so every condition of a matched set has the same sole and
    other peers; retries (vtry) only change which second peer C2 adds.
    """
    scripted = L.scripted()
    pool = [c for c in L.peer_cands if swept_clear(c, scripted, ALL_T, margin=0.5)]
    pool = [c for c in pool if max_distance(c, L.ego, COMM_WIN) < COMM - 2.0]
    rng.shuffle(pool)
    blockers = L.occluders + [L.ego]
    chosen = []
    if not connected_occ:
        sole = next((c for c in pool if peer_sees(world, L, c, blockers) >= 0.7), None)
        if sole is None:
            return None
        chosen.append(sole)
    others = []
    for c in pool:
        if len(others) >= n_other:
            break
        if c in chosen or any(not swept_clear(c, [q], ALL_T, margin=0.5) for q in chosen + others):
            continue
        if peer_sees(world, L, c, blockers + chosen) <= 0.15:
            others.append(c)
    if cond == 'C2':
        second = [c for c in pool if c not in chosen + others and
                  all(swept_clear(c, [q], ALL_T, margin=0.5) for q in chosen + others) and
                  peer_sees(world, L, c, blockers + chosen) >= 0.5]
        if not second:
            raise NoSecondPeer('no second peer position sees V (C2 not constructible for this layout)')
        chosen.append(second[vtry % len(second)])
    return chosen + others


# v4 (DECISIONS.md section 10): C3/C4 retries change V's timing instead of rebuilding the identical scene. Off unless
# IDC_VARY_RETRIES=1, so the v3 pilot suite still rebuilds exactly.
VARY_RETRIES = os.environ.get('IDC_VARY_RETRIES', '0') == '1'
C3_RETRY_DT = [-1.2, -1.6, -0.6, 1.2]        # s; V still interacts with the ego
C4_RETRY_GAP = [2.4, -2.4, 2.8, -2.8]        # s; V's arrival relative to the ego's, just beyond the 2 s PET bound
C4_RETRY_SCALE_P1 = [1.3, 1.6, 1.9, 2.2]     # P1: V must pull out later than in try 0
C4_RETRY_LEAD = [2.4, 2.8, 3.2, 4.8]         # s of ego travel: cut-in gap ahead of the ego (L1, L2)


def retry_motion(L, cond, vtry):
    """V's motion for retry vtry (>= 1) of C3 / C4; the chosen shift is stored in L.params['retry_shift']."""
    k = (vtry - 1) % 4
    if cond == 'C3':
        shift = {'dt': C3_RETRY_DT[k]}
    elif 'c4_shift_m' in L.params:
        shift = {'ds': L.params['ego_speed'] * C4_RETRY_LEAD[k]}
    elif 'offset_s' in L.params:                   # junction templates: V reaches the conflict offset_s after the ego
        shift = {'dt': C4_RETRY_GAP[k] - L.params['offset_s']}
    elif 'c4_shift_s' in L.params:
        shift = {'dt': L.params['c4_shift_s'] * C4_RETRY_SCALE_P1[k]}
    else:
        return None
    L.params['retry_shift'] = {a: float(v) for a, v in shift.items()}
    return L.v.motion.shifted(**shift)


def apply_variant(world, rng, L, cond, connected_occ, n_other, vtry=0):
    na = L.spec.get('na_conditions', [])
    if cond in na:
        raise NotApplicable('%s not applicable to %s' % (cond, L.code))
    roles = {'ego': L.ego, 'conflict': L.v, 'occluders': list(L.occluders)}
    if cond == 'C3':
        if not L.occluders:
            raise NotApplicable('C3 needs a vehicle occluder')
        roles['occluders'] = []
    if cond == 'C4':
        if L.v_c4 is None:
            raise NotApplicable('no C4 timing for ' + L.code)
        roles['conflict'] = Role('conflict', 'conflict', L.v.route, L.v_c4, L.v.hl, L.v.hw, L.v.height, bp=L.v.bp)
    if VARY_RETRIES and vtry > 0 and cond in ('C3', 'C4'):
        m = retry_motion(L, cond, vtry)
        if m is not None:
            roles['conflict'] = Role('conflict', 'conflict', L.v.route, m, L.v.hl, L.v.hw, L.v.height, bp=L.v.bp)
    if cond == 'C5':
        roles['conflict'] = Role('conflict', 'conflict', L.v.route, L.v_c5, L.v.hl, L.v.hw, L.v.height, bp=L.v.bp)
    if connected_occ and roles['occluders']:
        roles['occluders'][0].cav = True
    # peers are chosen on the C1 geometry (same peers across conditions) plus a second sighted peer for C2
    base = select_peers(world, random.Random(rng.random()), L, cond, connected_occ and bool(L.occluders), n_other,
                        vtry)
    if base is None:
        raise NoPeer('no peer with a clear sight line to V (%s)' % cond)
    roles['peers'] = base
    return roles


# ---------------------------------------------------------------------------------------------- record
class PlannedActor(scenarios.Kinematic):
    def __init__(self, world, bp, role):
        self.plan = role
        m = role.motion
        super(PlannedActor, self).__init__(world, bp, role.route, float(m.s(np.array([0.0]))[0]), 0.0,
                                           lateral=(lambda t, m=m: float(m.lateral(np.array([t]))[0])),
                                           role=role.name)

    def state(self, t):
        return float(self.plan.motion.s(np.array([t]))[0]), float(self.plan.motion.speed(t))


def _bp(world, rng, name):
    bp = world.get_blueprint_library().find(name)
    if bp.has_attribute('color'):
        bp.set_attribute('color', rng.choice(bp.get_attribute('color').recommended_values))
    if bp.has_attribute('role_name'):
        bp.set_attribute('role_name', 'scripted')
    return bp


VIDEO = {'dir': None}                                      # --video_dir: also render RGB cameras (for figures)


def spawn_video_cams(world, ego_actor, center_xy, out_dir):
    """Roof camera on the ego at the LiDAR position, and a top-down camera over the scene. Every tick is saved as
    <cam>/<world frame>.png. Returns (actors, info)."""
    bl = world.get_blueprint_library()
    cams, info = [], {}
    for name, w, h, fov in (('roof', 960, 540, 100), ('top', 960, 540, 90)):
        bp = bl.find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(w))
        bp.set_attribute('image_size_y', str(h))
        bp.set_attribute('fov', str(fov))
        if name == 'roof':
            cam = world.spawn_actor(bp, carla.Transform(carla.Location(x=0.0, z=1.9), carla.Rotation(pitch=-2.0)),
                                    attach_to=ego_actor)
        else:
            z = 62.0
            cam = world.spawn_actor(bp, carla.Transform(carla.Location(x=float(center_xy[0]), y=float(center_xy[1]),
                                                                       z=z), carla.Rotation(pitch=-90.0)))
            info['top'] = {'cx': float(center_xy[0]), 'cy': float(center_xy[1]), 'z': z, 'fov': fov, 'w': w, 'h': h}
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        cam.listen(lambda img, d=d: img.save_to_disk(os.path.join(d, '%08d.png' % img.frame)))
        cams.append(cam)
    return cams, info


def record(client, world, rng_bg, L, roles, out, meta_extra, seed):
    rec = recorder_mod.Recorder(client, out, seed=seed)
    movers, actors = [], []
    try:
        cav_roles = [roles['ego']] + [p for p in roles['peers']] + [o for o in roles['occluders'] if o.cav]
        others = [roles['conflict']] + [o for o in roles['occluders'] if not o.cav]
        for r in cav_roles + others:
            k = PlannedActor(world, _bp(world, rng_bg, r.bp), r)
            if k.actor is None:
                raise RuntimeError('spawn failed: ' + r.name)
            movers.append(k)
            actors.append(k.actor)
        cav_actors = movers[:len(cav_roles)]
        cav_ids = [k.actor.id for k in cav_actors]
        if not generate.check_agent_order(cav_ids):
            raise RuntimeError('agent id order %s' % cav_ids)
        world.tick()
        # background traffic near the ego start, away from every scripted path and the conflict zone
        bgc = CFG['background']
        paths = np.concatenate([r.boxes(ALL_T)[:, :2] for r in cav_roles + others])
        conf = np.asarray(L.conflict_xy)

        def avoid(loc):
            p = np.array([loc.x, loc.y])
            return np.min(np.linalg.norm(paths - p, axis=1)) < 8.0 or np.linalg.norm(p - conf) < 40.0
        e0 = roles['ego'].state(np.array([0.0]))
        center = carla.Location(x=float(e0[0][0]), y=float(e0[1][0]), z=float(e0[2][0]))
        bg = spawn_background_near(world, rng_bg, rng_bg.randint(*bgc['n']), center, bgc['near_r_m'][0],
                                   bgc['near_r_m'][1], [k.actor for k in movers], avoid=avoid)
        actors += bg
        generate.configure_tm(rec.tm, bg)
        for k in cav_actors:
            rec.add_vehicle_agent(k.actor)
        cams, track = [], []
        if VIDEO['dir']:
            e_mid = roles['ego'].state(np.array([T_CONF - 2.0]))
            cxy = 0.5 * (np.array([e_mid[0][0], e_mid[1][0]]) + conf)
            cams, cam_info = spawn_video_cams(world, cav_actors[0].actor, cxy, VIDEO['dir'])

        # background cars yield: one that would come within 7 m of a scripted car's planned path in the next 2 s
        # brakes to a stop and stays (scripted cars cannot react; a TM car must not drive into them)
        fine_t = np.arange(0.0, T_END + 2.5, 0.25)
        plan_xy = np.stack([np.stack(r.state(fine_t)[:2], -1) for r in cav_roles + others])   # (R, T, 2)
        stopped = set()

        def yield_check(t):
            k0, k1 = int(t / 0.25), int((t + 2.0) / 0.25) + 1
            ahead = plan_xy[:, k0:k1].reshape(-1, 2)
            for v in bg:
                if v.id in stopped:
                    continue
                loc = v.get_location()
                vel = v.get_velocity()
                p = np.array([loc.x, loc.y])
                fut = p + np.array([vel.x, vel.y]) * np.array([[0.0], [0.5], [1.0], [1.5], [2.0]])
                d = np.min(np.linalg.norm(ahead[None] - fut[:, None], axis=-1))
                if d < 7.0:
                    v.set_autopilot(False, rec.tm.get_port())
                    v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
                    stopped.add(v.id)

        def before_tick(count):
            t = (count + 1) * 0.05
            if count % 5 == 0:
                yield_check(t)
            cmds = []
            for k in movers:
                tf, v = k.target(t)
                cmds.append(carla.command.ApplyTransform(k.actor, tf))
                rec.speed_override[k.actor.id] = 3.6 * v
            client.apply_batch_sync(cmds, False)
            if cams:
                track.append({'count': count + 1, 't': round(t, 3), 'world_frame': world.get_snapshot().frame + 1,
                              'roles': {r.name: [float(tf.location.x), float(tf.location.y), float(tf.rotation.yaw)]
                                        for r, k in zip(cav_roles + others, movers)
                                        for tf in [k.target(t)[0]]}})

        t0 = time.time()
        for _ in range(int(round(T_END / 0.05))):
            rec.tick(before_tick)
        ids = {r.name: k.actor.id for r, k in zip(cav_roles + others, movers)}
        if cams:
            for c in cams:
                c.stop()
                c.destroy()
            ext = {r.name: [r.hl, r.hw] for r in cav_roles + others}
            with open(os.path.join(VIDEO['dir'], 'track.json'), 'w') as f:
                json.dump({'cam': cam_info, 'track': track, 'ext': ext, 'roles': {
                    'ego': 'ego', 'conflict': 'conflict', 'peers': [p.name for p in roles['peers']],
                    'occluders': [o.name for o in roles['occluders']]}}, f)
        meta = dict(meta_extra)
        meta.update({
            'conflict_time_s': T_CONF, 'conflict_count': int(round(T_CONF / 0.05)), 'conflict_xy': L.conflict_xy,
            'roles': {'ego': ids['ego'], 'conflict': ids['conflict'],
                      'occluder': [{'id': ids[o.name], 'kind': o.tag, 'connected': o.cav} for o in roles['occluders']],
                      'peers': [{'id': ids[p.name], 'mode': p.tag} for p in roles['peers']],
                      'background': [v.id for v in bg]},
            'cav_ids': cav_ids, 'ego_route_xy': L.ego.route.as_list(), 'conflict_route_xy': roles['conflict'].route.as_list(),
            'plan': {r.name: r.meta() for r in cav_roles + others},
            'carla_server': client.get_server_version(), 'carla_client': client.get_client_version(),
            'lidar': dict(recorder_mod.LIDAR_ATTRS), 'saved_frames': len(rec.saved), 'wall_s': round(time.time() - t0, 1),
            'background_yielded': sorted(stopped),
        })
        rec.finish(meta)
        return meta
    finally:
        rec.close()
        client.apply_batch([carla.command.DestroyActor(a) for a in actors])


def to_py(x):
    if isinstance(x, dict):
        return {str(k): to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True)
    ap.add_argument('--layout_seed', type=int, required=True)
    ap.add_argument('--condition', required=True, choices=['C1', 'C2', 'C3', 'C4', 'C5'])
    ap.add_argument('--matched_set', type=int, required=True)
    ap.add_argument('--variant_try', type=int, default=0)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--town', default=None)
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--plan_only', action='store_true')
    ap.add_argument('--video_dir', default=None, help='also render roof and top-down RGB cameras into this folder')
    args = ap.parse_args()
    VIDEO['dir'] = args.video_dir
    spec = yaml.safe_load(open(os.path.join(os.path.dirname(HERE), 'templates', args.template + '.yaml')))
    rng = random.Random(args.layout_seed)
    town = args.town or rng.choice(CFG['towns'])
    client, world = generate.connect(args.host, args.port, town)
    if args.port != 2000:                                   # second CARLA server: its own traffic-manager port
        _tm = client.get_trafficmanager
        client.get_trafficmanager = lambda port=None, _tm=_tm: _tm(port or args.port + 6000)
    name = '%s_m%03d_%s' % (args.template, args.matched_set, args.condition)
    out = os.path.join(args.out_root, name)
    try:
        builder = junction_layout if spec['site'] in ('crossing', 'left_turn', 'follower_left', 'right_merge') \
            else straight_layout
        L = builder(world, rng, args.template, spec)
        lay = random.Random(args.layout_seed * 31 + 7)
        connected_occ = lay.random() < spec.get('connected_occluder_prob', 0.0) and bool(L.occluders)
        n_other = lay.randint(*spec['n_other_peers'])
        vr = random.Random(args.layout_seed * 131)
        roles = apply_variant(world, vr, L, args.condition, connected_occ, n_other, args.variant_try)
    except NoLayout as e:
        print('NOLAYOUT', e, flush=True)
        sys.exit(3)
    except NotApplicable as e:
        print('NOTAPPLICABLE', e, flush=True)
        sys.exit(4)
    except NoPeer as e:
        print('NOPEER', e, flush=True)
        sys.exit(5)
    except NoSecondPeer as e:
        print('NOSECOND', e, flush=True)
        sys.exit(6)
    diag = {'occ_share': L.occ_share, 'map_occluder': L.map_occluder, 'n_peers': len(roles['peers']),
            'peer_modes': [p.tag for p in roles['peers']], 'connected_occluder': connected_occ,
            'town': L.site.get('town'), 'params': L.params, 'site': L.site}
    print('PLAN ' + json.dumps(to_py(diag)), flush=True)
    if args.plan_only:
        return
    meta = {'type': args.template, 'template': args.template, 'family': spec['family'], 'nhtsa': spec['nhtsa'],
            'template_name': spec['name'], 'target_condition': args.condition, 'matched_set': args.matched_set,
            'layout_seed': args.layout_seed, 'variant_try': args.variant_try, 'seed': args.layout_seed,
            'town': L.site.get('town'), 'benign_twin': args.condition == 'C5',
            'occluder_kind': [o.tag for o in roles['occluders']] or (['O-GE'] if L.map_occluder else []),
            'connected_occluder': connected_occ and bool(roles['occluders']), 'map_occluder': L.map_occluder,
            'params': L.params, 'site': L.site, 'plan_diag': diag, 'generator': 'idc_v3/construct/build.py'}
    os.makedirs(out, exist_ok=True)
    meta = record(client, world, random.Random(args.layout_seed + 17), L, roles, out, to_py(meta), args.layout_seed)
    print('SAVED %s %d frames %.0fs' % (out, meta['saved_frames'], meta['wall_s']), flush=True)


if __name__ == '__main__':
    main()
