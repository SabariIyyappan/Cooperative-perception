# -*- coding: utf-8 -*-
"""
Unit tests for the planner-free labeler (brief §12 tests 3 and 4, plus the interaction rules).

  python -m unittest opencood.tools.idc_v3.tests.test_label_v3 -v      (from CoAlign/)
"""

import math
import unittest

import numpy as np

from opencood.tools.idc_v3.geom import obb_distance
from opencood.tools.idc_v3.label_v3 import condition, interaction, label_frame, load_cfg

DT = 0.1
HL, HW = 2.4, 1.0


def track(x0, y0, yaw, v, n, stop_at=None, decel=4.0):
    """Constant-speed track along yaw; optional stop with decel so that it halts at arc length stop_at."""
    s, sp, out = 0.0, v, []
    for _ in range(n):
        out.append([x0 + s * math.cos(yaw), y0 + s * math.sin(yaw), yaw, HL, HW])
        if stop_at is not None:
            rem = stop_at - s
            if rem <= 0:
                sp = 0.0
            elif sp > 0 and sp * sp / (2 * decel) >= rem:
                sp = max(sp - decel * DT, 0.0)
        s += sp * DT
    return np.array(out)


def lane_change(x0, y0, v, n, y1, t0, dur):
    """Along +x at speed v, lateral smoothstep from y0 to y1 between t0 and t0+dur."""
    out = []
    for k in range(n):
        t = k * DT
        u = min(max((t - t0) / dur, 0.0), 1.0)
        y = y0 + (y1 - y0) * (3 * u * u - 2 * u ** 3)
        out.append([x0 + v * t, y, 0.0, HL, HW])
    return np.array(out)


class TestInteraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_cfg()
        cls.K = int(round(cls.cfg['route_horizon_s'] / DT)) + 1

    def run_pair(self, e, o):
        v = np.ones(self.K, dtype=bool)
        return interaction(e[:self.K], v, o[:self.K], v, DT, self.cfg)

    def test_crossing_same_time_interacts(self):
        # ego +x from (-30, 0) at 10 m/s; crosser +y from (0, -30) at 10 m/s: both at the origin at 3 s
        e = track(-30, 0, 0.0, 10, self.K)
        o = track(0, -30, math.pi / 2, 10, self.K)
        r = self.run_pair(e, o)
        self.assertTrue(r['interacts'])
        self.assertLess(r['t_int'], 3.5)

    def test_stop_line_waiter_not_interacting(self):
        # brief §12 test 3: the crosser stops 6 m before the ego's lane (at y = -6 - HL) and waits
        e = track(-30, 0, 0.0, 10, self.K)
        o = track(0, -30, math.pi / 2, 10, self.K, stop_at=30 - 6 - HL - HW)
        r = self.run_pair(e, o)
        self.assertFalse(r['path_conflict'])
        self.assertFalse(r['interacts'])

    def test_crossing_outside_pet_not_interacting(self):
        # crosser arrives 3.5 s after the ego (> pet_s = 2 s): C4-style timing shift
        e = track(-30, 0, 0.0, 10, self.K)
        o = track(0, -65, math.pi / 2, 10, self.K)
        r = self.run_pair(e, o)
        self.assertTrue(r['path_conflict'])
        self.assertFalse(r['interacts'])

    def test_follower_never_interacts(self):
        e = track(0, 0, 0.0, 10, self.K)
        o = track(-8, 0, 0.0, 10, self.K)
        r = self.run_pair(e, o)
        self.assertTrue(r['follower'])
        self.assertFalse(r['interacts'])

    def test_curved_approach_crosser_not_follower(self):
        # regression (S2 seed0102): ego on a curve heading 149 deg, crosser heading 180 deg slightly behind the
        # ego's lateral axis but 60 m to the side: not a follower
        e = track(0, 0, math.radians(149), 10, self.K)
        o = track(33, 50, math.pi, 10, self.K)
        self.assertFalse(self.run_pair(e, o)['follower'])

    def test_steady_lead_not_interacting(self):
        e = track(0, 0, 0.0, 10, self.K)
        o = track(15, 0, 0.0, 10, self.K)        # 1.5 s headway, constant gap
        self.assertFalse(self.run_pair(e, o)['interacts'])

    def test_adjacent_lane_not_interacting(self):
        e = track(0, 0, 0.0, 10, self.K)
        o = track(2, 3.5, 0.0, 10, self.K)       # alongside, next lane
        r = self.run_pair(e, o)
        self.assertFalse(r['path_conflict'])
        self.assertFalse(r['interacts'])

    def test_oncoming_own_lane_not_interacting(self):
        e = track(0, 0, 0.0, 10, self.K)
        o = track(80, 3.5, math.pi, 10, self.K)
        self.assertFalse(self.run_pair(e, o)['interacts'])

    def test_stopped_vehicle_ahead_interacts(self):
        # R1 reveal: stopped car 30 m ahead in the ego's lane, ego does not brake
        e = track(0, 0, 0.0, 10, self.K)
        o = track(30, 0, 0.0, 0, self.K)
        r = self.run_pair(e, o)
        self.assertTrue(r['approach'])
        self.assertTrue(r['interacts'])

    def test_cut_in_ahead_interacts(self):
        # cut-in from the next lane into the ego's lane 8 m ahead at the same speed, starting at 1 s
        e = track(0, 0, 0.0, 10, self.K)
        o = lane_change(8, 3.5, 10, self.K, 0.0, 1.0, 2.0)
        r = self.run_pair(e, o)
        self.assertTrue(r['pet_hit'])
        self.assertTrue(r['interacts'])

    def test_left_turn_across_oncoming(self):
        # T-family: ego turns left across an oncoming car that reaches the junction at the same time
        n = self.K
        e = []
        for k in range(n):
            t = k * DT
            if t < 2.0:
                e.append([-20 + 10 * t, 0, 0.0, HL, HW])
            else:
                a = min((t - 2.0) * 10 / 8.0, math.pi / 2)        # 8 m radius quarter turn
                e.append([8 * math.sin(a), 8 - 8 * math.cos(a), a, HL, HW])
        e = np.array(e)
        o = track(40, 3.5, math.pi, 12, n)
        self.assertTrue(self.run_pair(e, o)['interacts'])

    def test_horizon_limits(self):
        # crossing at 6 s is beyond T_s = 4 s
        e = track(-60, 0, 0.0, 10, self.K)
        o = track(0, -60, math.pi / 2, 10, self.K)
        self.assertFalse(self.run_pair(e, o)['interacts'])


class TestConditions(unittest.TestCase):
    def test_table(self):
        self.assertEqual(condition(True, 1, True, False), 'C1')
        self.assertEqual(condition(True, 2, True, False), 'C2')
        self.assertEqual(condition(False, 0, True, False), 'C3')
        self.assertEqual(condition(True, 1, False, False), 'C4')
        self.assertEqual(condition(True, 0, True, False), 'C0')
        self.assertEqual(condition(True, 1, True, True), 'cav')     # brief §12 test 4


class FakeScene:
    """Minimal ScenarioData stand-in: ego '1', peer '2' (connected), objects 10 (crosser) and 2's body."""

    def __init__(self, n=81):
        self.name = 'fake'
        self.timestamps = [f'{2 * k:06d}' for k in range(n)]
        self.time = np.arange(n) * DT
        self.cav_ids = ['1', '2']
        self.ids = np.array([1, 2, 10])
        self.id_index = {1: 0, 2: 1, 10: 2}
        self.box = np.stack([track(-30, 0, 0.0, 10, n), track(0, -30, math.pi / 2, 10, n) + [0, -15, 0, 0, 0],
                             track(0, -30, math.pi / 2, 10, n)])
        self.valid = np.ones((3, n), dtype=bool)

    def frame_agents(self, ti):
        return ['1', '2']

    def n_future_steps(self, ti):
        return len(self.timestamps) - 1 - ti


class TestLabelFrame(unittest.TestCase):
    def test_crosser_idc_and_cav_body_excluded(self):
        cfg = load_cfg()
        sd = FakeScene()
        # the crosser: ego sees 0 points, peer 2 sees 50; the peer body (id 2) is seen by the ego
        vis = {'objects': {10: {'vis': {'1': (0, 0.0, ()), '2': (50, 1.0, ())}},
                           2: {'vis': {'1': (40, 1.0, ()), '2': (0, 0.0, ())}}}}
        fr = label_frame(sd, 0, vis, cfg)
        by = {r['id']: r for r in fr['objects']}
        self.assertTrue(by[10]['idc'])
        self.assertEqual(by[10]['cond'], 'C1')
        self.assertFalse(by[2]['idc'])
        self.assertEqual(by[2]['cond'], 'cav')
        self.assertNotIn(1, by)                    # the ego itself is never an object

    def test_second_peer_makes_c2(self):
        cfg = load_cfg()
        sd = FakeScene()
        sd.cav_ids = ['1', '2', '3']
        sd.frame_agents = lambda ti: ['1', '2', '3']
        vis = {'objects': {10: {'vis': {'1': (1, 0.0, ()), '2': (50, 1.0, ()), '3': (5, 1.0, ())}}}}
        r = {x['id']: x for x in label_frame(sd, 0, vis, cfg)['objects']}[10]
        self.assertEqual(r['cond'], 'C2')
        self.assertTrue(r['tier2'])


class TestGeom(unittest.TestCase):
    def test_obb_distance(self):
        a = np.array([0, 0, 0, 2, 1.0])
        self.assertAlmostEqual(float(obb_distance(a, np.array([7, 0, 0, 2, 1.0]))), 3.0)
        self.assertAlmostEqual(float(obb_distance(a, np.array([0, 5, 0, 2, 1.0]))), 3.0)
        self.assertEqual(float(obb_distance(a, np.array([1, 0, 0.3, 2, 1.0]))), 0.0)
        d = obb_distance(np.stack([a, a]), np.array([[7, 0, 0, 2, 1.0], [0, 5, math.pi / 2, 2, 1.0]]))
        np.testing.assert_allclose(d, [3.0, 2.0])


if __name__ == '__main__':
    unittest.main()
