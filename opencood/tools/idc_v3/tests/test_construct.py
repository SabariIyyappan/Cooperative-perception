# -*- coding: utf-8 -*-
"""
Unit tests for the constructive generator's planning geometry (no CARLA server needed): brief §12 tests 2a and 2b
at the planning level, plus motion integration. The recorded-scene versions of tests 1, 2, 2a, 2b and 8 are
checked by construct/accept.py on every scene (labels == target condition) and reported in the G1 report.

  python -m unittest opencood.tools.idc_v3.tests.test_construct -v      (from CoAlign/)
"""

import math
import unittest

import numpy as np

from opencood.tools.idc_v3.construct.plan import Motion, Role, sight, swept_clear


class FakeRoute(object):
    """Straight route from (x0, y0) along yaw_deg, length L (attributes as idc_bench.scenarios.Route)."""

    def __init__(self, x0, y0, yaw_deg, L=300.0):
        s = np.arange(0.0, L, 0.5)
        r = math.radians(yaw_deg)
        self.xy = np.stack([x0 + s * math.cos(r), y0 + s * math.sin(r)], axis=-1)
        self.z = np.zeros(len(s))
        self.yaw = np.full(len(s), float(yaw_deg))


def role(name, x0, y0, yaw, motion, kind='other', h=1.5):
    return Role(name, kind, FakeRoute(x0, y0, yaw), motion, hl=2.3, hw=1.0, height=h)


T = np.arange(7.0, 9.5 + 1e-6, 0.25)


class TestMotion(unittest.TestCase):
    def test_const_and_stop(self):
        m = Motion.const(10.0, 5.0)
        np.testing.assert_allclose(m.s(np.array([0.0, 2.0])), [10.0, 20.0])
        # brake 10 -> 0 m/s between t=2 and t=4: distance 10 m, then standing
        m = Motion(0.0, [(0.0, 10.0), (2.0, 10.0), (4.0, 0.0), (10.0, 0.0)])
        np.testing.assert_allclose(m.s(np.array([2.0, 4.0, 8.0])), [20.0, 30.0, 30.0])

    def test_shift_and_lateral(self):
        m = Motion.const(0.0, 10.0, 0.0, [(5.0, 2.0, 0.0, 3.5)])
        d = m.shifted(dt=3.0)
        self.assertAlmostEqual(float(d.s(np.array([3.0]))[0]), 0.0)
        self.assertAlmostEqual(float(m.lateral(np.array([4.9]))[0]), 0.0)
        self.assertAlmostEqual(float(m.lateral(np.array([7.1]))[0]), 3.5)
        self.assertAlmostEqual(float(d.lateral(np.array([7.1]))[0]), 0.0, places=3)


class TestSight(unittest.TestCase):
    def setUp(self):
        # ego +x towards the origin, V +y towards the origin: both reach it at t = 11 s
        self.ego = role('ego', -110.0, 0.0, 0.0, Motion.const(0.0, 10.0), 'ego')
        self.v = role('v', 0.0, -110.0, 90.0, Motion.const(0.0, 10.0), 'conflict')

    def test_clear_without_occluder(self):
        self.assertEqual(sight(self.ego, self.v, [], T)['share'], 0.0)

    def test_parked_row_blocks(self):
        # row of tall parked cars on the corner between the two approaches (at x = -4..-3, y = -10..-30)
        row = [role('o%d' % i, -3.5, -12.0 - 5.5 * i, 90.0, Motion.const(0.0, 0.0), 'occluder', h=1.9)
               for i in range(4)]
        s = sight(self.ego, self.v, row, T)
        self.assertGreater(s['share'], 0.5)
        # a low car (0.3 m) never blocks a LiDAR at 1.9 m looking at 0.6-1.2 m targets just behind it ... mostly
        low = [role('l%d' % i, -3.5, -12.0 - 5.5 * i, 90.0, Motion.const(0.0, 0.0), 'occluder', h=0.3)
               for i in range(4)]
        self.assertLess(sight(self.ego, self.v, low, T)['share'], s['share'])

    def test_hidden_follower(self):
        # brief §12 test 2b (planning level): oncoming V follows an oncoming leader O 8 m ahead in the same lane;
        # seen from the ego (approaching head-on in the next lane) V is hidden behind O
        ego = role('ego', -100.0, 0.0, 0.0, Motion.const(0.0, 10.0), 'ego')
        o = role('o', 100.0, -3.5, 180.0, Motion.const(0.0, 8.0), 'occluder', h=1.9)
        v = role('v', 100.0, -3.5, 180.0, Motion.const(-12.6, 8.0), 'conflict')
        times = np.arange(2.0, 5.0, 0.25)
        self.assertGreater(sight(ego, v, [o], times)['share'], 0.8)
        # once V leaves O's shadow by turning (lateral move into the ego's lane) it becomes visible
        v_turn = role('v', 100.0, -3.5, 180.0, Motion.const(-12.6, 8.0, 0.0, [(4.0, 1.0, 0.0, 4.0)]), 'conflict')
        late = np.arange(5.5, 7.0, 0.25)
        self.assertLess(sight(ego, v_turn, [o], late)['share'], 0.5)


class TestSwept(unittest.TestCase):
    def test_crossing_paths_overlap_detected(self):
        ego = role('ego', -110.0, 0.0, 0.0, Motion.const(0.0, 10.0))
        v = role('v', 0.0, -110.0, 90.0, Motion.const(0.0, 10.0))
        self.assertFalse(swept_clear(ego, [v], np.arange(0, 13, 0.1)))
        v_late = role('v', 0.0, -110.0, 90.0, Motion.const(0.0, 10.0).shifted(dt=4.0))
        self.assertTrue(swept_clear(ego, [v_late], np.arange(0, 13, 0.1)))


if __name__ == '__main__':
    unittest.main()
