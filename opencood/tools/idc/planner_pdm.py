# -*- coding: utf-8 -*-
"""
IDC stage 4: PDM-Closed-style planner and ground-truth evaluation.

Re-implements the logic of tuplan_garage's PDM-Closed (Dauner et al., CoRL 2023)
without the nuPlan devkit or a map:
  centerline   ego's logged path (geometry only, see scene_builder)
  proposals    IDM policies at speed_limit_fractions x speed limit along the path
               (no lateral offsets: no drivable-area map to reject them)
  forecast     constant velocity for every known object (or ground truth, 'oracle')
  leading agent nearest object ahead whose forecast box intersects the driving
               corridor (path buffered by ego half-width), plus a virtual stop line
  scoring      no-at-fault-collision (multiplicative) x weighted(progress 5, TTC 5,
               comfort 2) / 12, nuPlan collision typing and TTC projections
  emergency    brake at -4.05 m/s^2 if the best proposal collides within 2 s and
               ego speed <= 5 m/s
'idm' mode keeps only the fraction-1.0 IDM policy (no scoring): the cross-check planner.

Ground-truth evaluation (evaluate_gt) rolls a chosen plan out against logged
futures of all actors: at-fault collisions, per-object min TTC, and the PDM
score with progress normalised by a free-road reference (cost = 1 - score).
"""

import math

import numpy as np

from opencood.tools.idc.geometry import HL, HW, X, Y, YAW, box_corners, obb_overlap, \
    relative_angle, segment_hits_box2d, wrap


# ---------------------------------------------------------------- observations
def forecast_boxes(scene, n_steps, mode='cv'):
    """(N, n_steps+1, 5) forecast boxes of the objects present at t, and velocities (N, n_steps+1, 2)."""
    ob = scene['objects']
    dt = scene['dt']
    t = np.arange(n_steps + 1) * dt
    boxes = np.repeat(ob['box0'][:, None, :], n_steps + 1, axis=1)
    boxes[..., X] += ob['vel0'][:, None, 0] * t[None]
    boxes[..., Y] += ob['vel0'][:, None, 1] * t[None]
    vel = np.repeat(ob['vel0'][:, None, :], n_steps + 1, axis=1)
    if mode == 'oracle':
        gt = scene['gt']
        row = {int(o): i for i, o in enumerate(gt['ids'])}
        m = min(n_steps + 1, gt['boxes'].shape[1])
        for j, oid in enumerate(ob['ids']):
            i = row[int(oid)]
            ok = gt['valid'][i, :m]
            boxes[j, :m][ok] = gt['boxes'][i, :m][ok]
        vel[:, 1:] = np.diff(boxes[..., :2], axis=1) / dt
    return boxes, vel


def gt_observation(scene):
    gt = scene['gt']
    dt = scene['dt']
    vel = np.zeros(gt['boxes'].shape[:2] + (2,))
    vel[:, 1:] = np.diff(gt['boxes'][..., :2], axis=1) / dt
    ok = gt['valid'][:, 1:] & gt['valid'][:, :-1]
    vel[:, 1:][~ok] = 0.0
    # first step: use the scene's velocity at t when the object is present at t
    row = {int(o): j for j, o in enumerate(scene['objects']['ids'])}
    for i, oid in enumerate(gt['ids']):
        if int(oid) in row:
            vel[i, 0] = scene['objects']['vel0'][row[int(oid)]]
        elif gt['valid'][i, 1]:
            vel[i, 0] = vel[i, 1]
    return {'ids': gt['ids'], 'boxes': gt['boxes'], 'valid': gt['valid'], 'vel': vel}


class Planner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = cfg['dt']
        self.n = int(round(cfg['proposal_horizon_s'] / self.dt))
        self.ttc_steps = list(cfg['planner_ttc_steps'])

    # ---------------------------------------------------------- per-frame prep
    def prepare(self, scene, prediction=None):
        """Coalition-independent work: forecasts and their projection on the corridor."""
        cfg = self.cfg
        prediction = prediction or cfg['prediction']
        n_obs = self.n + max(self.ttc_steps)
        boxes, vel = forecast_boxes(scene, n_obs, prediction)
        path = scene['path']
        ego = scene['ego']
        hw_ego = ego['box'][HW]
        N = len(boxes)
        vmax = max(cfg['speed_limit_fractions']) * scene['speed_limit']
        corr_len = min(path.length, max(vmax, ego['speed']) * 2 * self.n * self.dt)
        in_corr = np.zeros((N, n_obs + 1), dtype=bool)
        s_min = np.full((N, n_obs + 1), np.inf)
        s_ctr = np.full((N, n_obs + 1), -np.inf)
        if N:
            pts = np.concatenate([box_corners(boxes), boxes[..., None, :2]], axis=-2)  # (N,T,5,2)
            s, d = path.project(pts.reshape(-1, 2))
            s = s.reshape(N, n_obs + 1, 5)
            d = d.reshape(N, n_obs + 1, 5)
            s_in = (s >= 0) & (s <= corr_len)
            inside = (np.abs(d) <= hw_ego) & s_in
            straddle = (d[..., :4].min(-1) < -hw_ego) & (d[..., :4].max(-1) > hw_ego) & s_in[..., :4].any(-1)
            in_corr = inside.any(-1) | straddle
            s_min = np.where(in_corr, s[..., :4].min(-1), np.inf)
            s_ctr = s[..., 4]
        return {'scene': scene, 'boxes': boxes, 'vel': vel, 'in_corr': in_corr,
                's_min': s_min, 's_ctr': s_ctr, 'prediction': prediction,
                'free_ref': None}

    # ---------------------------------------------------------- proposals
    def unroll(self, prep, known, fractions, target_v=None):
        """IDM unroll along the path. known: bool (N,). Returns s, v (P, n+1)."""
        cfg = self.cfg
        scene = prep['scene']
        ego = scene['ego']
        hl = ego['box'][HL]
        limit = scene['speed_limit']
        tv = np.asarray(fractions, dtype=np.float64) * limit if target_v is None else np.asarray(target_v)
        tv = np.maximum(tv, 0.1)
        P = len(tv)
        s = np.zeros((P, self.n + 1))
        v = np.zeros((P, self.n + 1))
        v[:, 0] = ego['speed']
        a_max, b_max = cfg['accel_max'], cfg['decel_max']
        s0, T, delta = cfg['min_gap_to_lead_agent'], cfg['headway_time'], cfg['idm_exponent']
        path_len = scene['path'].length
        stop_s = scene['stop_s']
        kn = np.where(known)[0]
        yaw_obj = prep['boxes'][..., YAW]
        speed_obj = np.linalg.norm(prep['vel'], axis=-1)
        for k in range(1, self.n + 1):
            for p in range(P):
                se = s[p, k - 1]
                gap, vl = path_len - se - hl, 0.0           # free driving: path end
                if stop_s is not None and stop_s > se:
                    g = stop_s - se - hl
                    if g < gap:
                        gap, vl = g, 0.0
                if len(kn):
                    m = prep['in_corr'][kn, k] & (prep['s_ctr'][kn, k] > se)
                    if m.any():
                        cand = kn[m]
                        g = prep['s_min'][cand, k] - se - hl
                        j = int(np.argmin(g))
                        if g[j] < gap:
                            o = cand[j]
                            _, _, h, _ = scene['path'].interpolate(se)
                            gap = g[j]
                            vl = speed_obj[o, k] * math.cos(wrap(yaw_obj[o, k] - h))
                va = v[p, k - 1]
                s_star = s0 + va * T + va * (va - vl) / (2 * math.sqrt(a_max * b_max))
                s_alpha = max(gap, s0)
                acc = a_max * (1 - (va / tv[p]) ** delta - (s_star / s_alpha) ** 2)
                acc = min(max(acc, -b_max), a_max)
                s[p, k] = se + self.dt * va
                v[p, k] = max(va + self.dt * acc, 0.0)
        return s, v

    def states(self, scene, s, v):
        """(P, n+1) progress/speed -> boxes (P, n+1, 5), yaw, kappa."""
        x, y, yaw, kappa = scene['path'].interpolate(s)
        b = np.zeros(s.shape + (5,))
        b[..., X], b[..., Y], b[..., YAW] = x, y, yaw
        b[..., HL] = scene['ego']['box'][HL]
        b[..., HW] = scene['ego']['box'][HW]
        return b, kappa

    # ---------------------------------------------------------- scoring
    def _collisions(self, ego_b, ego_v, obs_b, obs_v, obs_valid, inflate=0.0):
        """
        nuPlan at-fault collision typing over time for one ego trajectory.
        ego_b (T,5), ego_v (T,), obs_b (N,T',5), obs_valid (N,T').
        Returns first at-fault step (inf), set of at-fault ids (indices),
        set of non-at-fault collided indices.
        """
        cfg = self.cfg
        T = len(ego_b)
        ob = obs_b[:, :T].copy()
        ob[..., HL] += inflate
        ob[..., HW] += inflate
        hit = obb_overlap(ego_b[None], ob) & obs_valid[:, :T]
        first = math.inf
        at_fault, ignored = set(), set()
        if not hit.any():
            return first, at_fault, ignored
        for k in range(T):
            for i in np.where(hit[:, k])[0]:
                if i in ignored or i in at_fault:
                    continue
                eb, b = ego_b[k], ob[i, k]
                if ego_v[k] <= cfg['stopped_speed']:
                    fault = False                                   # stopped ego
                elif np.linalg.norm(obs_v[i, k]) <= cfg['stopped_speed']:
                    fault = True                                    # stopped track
                elif relative_angle(eb[:2], eb[YAW], b[:2]) > math.radians(cfg['agent_behind_deg']):
                    fault = False                                   # active rear
                else:
                    c = box_corners(eb)
                    fault = segment_hits_box2d(c[0], c[1], b)       # front bumper; lateral -> not at fault
                if fault:
                    at_fault.add(int(i))
                    first = min(first, k)
                else:
                    ignored.add(int(i))
        return first, at_fault, ignored

    def _ttc_conflict(self, eb, agent_xy):
        """nuPlan counts agents ahead, or not behind inside intersections (no map: ttc_rule)."""
        ang = relative_angle(eb[:2], eb[YAW], agent_xy)
        if self.cfg['ttc_rule'] == 'ahead':
            return ang < math.radians(self.cfg['agent_ahead_deg'])
        return ang <= math.radians(self.cfg['agent_behind_deg'])

    def _ttc(self, ego_b, ego_v, obs_b, obs_valid, steps, skip, inflate=0.0, horizon=None):
        """
        Per object minimum projected time to collision (nuPlan style): ego box moved
        along its heading at its speed by d steps vs the object at k+d.
        Returns (N,) min TTC in seconds (inf if none) over k < horizon.
        """
        cfg = self.cfg
        T = len(ego_b) if horizon is None else horizon + 1
        N, Tobs = obs_b.shape[:2]
        out = np.full(N, np.inf)
        if N == 0:
            return out
        ob = obs_b.copy()
        ob[..., HL] += inflate
        ob[..., HW] += inflate
        for d in steps:
            dtau = d * self.dt
            ks = np.arange(min(T, Tobs - d))
            if len(ks) == 0:
                continue
            e = ego_b[ks].copy()
            e[:, X] += np.cos(e[:, YAW]) * ego_v[ks] * dtau
            e[:, Y] += np.sin(e[:, YAW]) * ego_v[ks] * dtau
            o = ob[:, ks + d]
            hit = obb_overlap(e[None], o) & obs_valid[:, ks + d]
            hit &= (ego_v[ks] >= cfg['ttc_stopped_speed'])[None]
            for i, kk in zip(*np.where(hit)):
                if i in skip or dtau >= out[i]:
                    continue
                if self._ttc_conflict(ego_b[ks[kk]], o[i, kk, :2]):
                    out[i] = dtau
        return out

    def _comfort(self, v, kappa):
        c = self.cfg['comfort']
        dt = self.dt
        a = np.gradient(v, dt, axis=-1)
        j = np.gradient(a, dt, axis=-1)
        lat = v ** 2 * kappa
        yr = v * kappa
        ya = np.gradient(yr, dt, axis=-1)
        ok = (a > c['min_lon_accel']).all(-1) & (a < c['max_lon_accel']).all(-1)
        ok &= (np.abs(j) < c['max_abs_lon_jerk']).all(-1)
        ok &= (np.abs(lat) < c['max_abs_lat_accel']).all(-1)
        ok &= (np.abs(yr) < c['max_abs_yaw_rate']).all(-1)
        ok &= (np.abs(ya) < c['max_abs_yaw_accel']).all(-1)
        return ok.astype(np.float64)

    def score(self, ego_b, v, kappa, s, obs_b, obs_v, obs_valid, progress_ref=None, inflate=0.0):
        """PDM aggregate for P trajectories. Returns score (P,), first collision step (P,)."""
        cfg = self.cfg
        w = cfg['weights']
        P = len(ego_b)
        multi = np.ones(P)
        ttc = np.ones(P)
        first = np.full(P, math.inf)
        for p in range(P):
            f, af, ign = self._collisions(ego_b[p], v[p], obs_b, obs_v, obs_valid, inflate)
            if af:
                multi[p] = 0.0
                first[p] = f
            t = self._ttc(ego_b[p], v[p], obs_b, obs_valid, self.ttc_steps, ign, inflate)
            if np.isfinite(t).any():
                ttc[p] = 0.0
        raw = np.clip(s[:, -1] - s[:, 0], 0, None)
        if progress_ref is None:
            raw = raw * multi
            mx = raw.max()
            if mx > cfg['progress_distance_threshold']:
                prog = raw / mx
            else:
                prog = np.ones(P)
                prog[multi == 0] = 0.0
        else:
            prog = np.clip(raw / progress_ref, 0, 1) if progress_ref > cfg['progress_distance_threshold'] \
                else np.ones(P)
        comfort = self._comfort(v, kappa)
        weighted = (w['progress'] * prog + w['ttc'] * ttc + w['comfort'] * comfort) / \
            (w['progress'] + w['ttc'] + w['comfort'])
        return multi * weighted, first

    # ---------------------------------------------------------- plan
    def plan(self, prep, known):
        """known: bool (N,) mask over scene objects. Returns the chosen trajectory."""
        cfg = self.cfg
        scene = prep['scene']
        kn = np.asarray(known, dtype=bool)
        if cfg['planner'] == 'idm':
            s, v = self.unroll(prep, kn, [1.0])
            best, emergency = 0, False
            scores = np.ones(1)
        else:
            s, v = self.unroll(prep, kn, cfg['speed_limit_fractions'])
            b, kappa = self.states(scene, s, v)
            ob = prep['boxes'][kn]
            scores, first = self.score(b, v, kappa, s, ob, prep['vel'][kn],
                                       np.ones(ob.shape[:2], dtype=bool))
            best = int(np.argmax(scores))
            eb = cfg['emergency_brake']
            emergency = first[best] * self.dt <= eb['time_to_collision_s'] and \
                scene['ego']['speed'] <= eb['max_ego_speed']
            if emergency:
                t = np.arange(self.n + 1) * self.dt
                v0 = scene['ego']['speed']
                vb = np.maximum(v0 - eb['decel'] * t, 0.0)
                sb = np.r_[0.0, np.cumsum((vb[:-1] + vb[1:]) / 2 * self.dt)]
                s, v = sb[None], vb[None]
                best = 0
        s, v = s[best], v[best]
        b, kappa = self.states(scene, s[None], v[None])
        return {'s': s, 'v': v, 'box': b[0], 'kappa': kappa[0], 'emergency': bool(emergency),
                'scores': scores, 'decision': self.decision(v),
                'beyond_logged_path': bool(s[-1] > scene.get('path_logged_len', np.inf))}

    def decision(self, v):
        cfg = self.cfg
        m = int(round(cfg['decision_window_s'] / self.dt))
        acc = (v[m] - v[0]) / (m * self.dt)
        if acc < cfg['decision_brake']:
            return 'brake'
        if acc < cfg.get('decision_slow', 0.0):
            return 'slow'
        return 'proceed'

    # ---------------------------------------------------------- ground truth
    def free_reference(self, prep):
        """Progress of the fastest IDM policy on an empty road over the GT horizon."""
        if prep['free_ref'] is None:
            s, _ = self.unroll(prep, np.zeros(len(prep['boxes']), dtype=bool), [1.0])
            prep['free_ref'] = s[0]
        return prep['free_ref']

    def evaluate_gt(self, prep, plan, gt_obs, horizon_steps):
        """
        Roll the chosen plan against ground-truth futures of all actors.
        Returns dict with at_fault (bool), at_fault_ids (set of actor ids),
        min_ttc (dict id -> s, finite only), cost (1 - PDM score on GT).
        """
        cfg = self.cfg
        H = horizon_steps
        eb, v, kappa, s = plan['box'][:H + 1], plan['v'][:H + 1], plan['kappa'][:H + 1], plan['s'][:H + 1]
        ob, ov, val = gt_obs['boxes'], gt_obs['vel'], gt_obs['valid']
        infl = cfg['box_inflation_m']
        first, af, ign = self._collisions(eb, v, ob, ov, val, infl)
        cap = int(round(cfg['ttc_cap_s'] / self.dt))
        ttc = self._ttc(eb, v, ob, val, range(0, cap + 1), ign, infl, horizon=H)
        ref = self.free_reference(prep)[H] - self.free_reference(prep)[0]
        score, _ = self.score(eb[None], v[None], kappa[None], s[None], ob[:, :H + 1], ov[:, :H + 1],
                              val[:, :H + 1], progress_ref=ref, inflate=infl)
        ids = gt_obs['ids']
        return {'at_fault': bool(af), 'at_fault_ids': {int(ids[i]) for i in af},
                'min_ttc': {int(ids[i]): float(t) for i, t in enumerate(ttc) if np.isfinite(t)},
                'cost': float(1.0 - score[0]), 'first_collision_step': first}
