# -*- coding: utf-8 -*-
"""Tests for metrics_ext (brief v4 §12 test 3, plus heading and corridor checks). Run from CoAlign/:
python -m unittest opencood.tools.idc_v4.tests.test_metrics_ext -v"""
import math
import unittest

import numpy as np

from opencood.tools.idc_v3.metrics_v3 import match_centre
from opencood.tools.idc_v4.metrics_ext import (front_yaw, fold90, fold180, in_corridor, match_centre_heading,
                                               val_stats)


def corners(x, y, yaw=0.0, l=4.8, w=2.0):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (0.0, 1.5):
        for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2)):
            pts.append([x + dx * c - dy * s, y + dx * s + dy * c, z])
    return np.array(pts)


class TestHeading(unittest.TestCase):
    def test_front_yaw(self):
        for deg in (0, 37, 90, -120, 180):
            self.assertAlmostEqual(fold180(front_yaw(corners(3, 4, math.radians(deg)))[0] - deg), 0, places=6)

    def test_folds(self):
        self.assertAlmostEqual(float(fold90(170)), 10)
        self.assertAlmostEqual(float(fold180(190)), 170)
        self.assertAlmostEqual(float(fold180(-350)), 10)

    def test_equals_centre_match_when_headings_true(self):
        """v4 §12 test 3: heading-aware matching = 2 m matching when every prediction has the true heading."""
        rng = np.random.default_rng(1)
        for _ in range(50):
            n = int(rng.integers(1, 12))
            yaw = rng.uniform(-math.pi, math.pi, n)
            xy = rng.uniform(-40, 40, (n, 2))
            gc = np.stack([corners(*p, a) for p, a in zip(xy, yaw)])
            ids = np.arange(100, 100 + n)
            m = int(rng.integers(0, 15))
            src = rng.integers(0, n, m)
            pc = np.stack([corners(*(xy[k] + rng.normal(0, 1.2, 2)), yaw[k]) for k in src]) if m else np.zeros((0, 8, 3))
            ps = rng.uniform(0, 1, m)
            a = match_centre(pc, ps, gc, ids, 2.0)
            for signed in (False, True):
                b = match_centre_heading(pc, ps, gc, ids, 2.0, 30.0, signed)
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])

    def test_turned_and_flipped(self):
        gc, ids = corners(10, 0, 0.0)[None], np.array([7])
        turned, flipped = corners(10, 0.3, math.pi / 2)[None], corners(10, 0.3, math.pi)[None]
        s = np.array([0.9])
        self.assertEqual(match_centre(turned, s, gc, ids, 2.0)[1][0], 7)
        self.assertEqual(match_centre_heading(turned, s, gc, ids, 2.0)[1][0], -1)
        self.assertEqual(match_centre_heading(flipped, s, gc, ids, 2.0, signed=False)[1][0], 7)
        self.assertEqual(match_centre_heading(flipped, s, gc, ids, 2.0, signed=True)[1][0], -1)

    def test_turned_box_does_not_block_true_one(self):
        """A higher-scoring wrong-heading box must not take the GT from a lower-scoring correct one."""
        gc, ids = corners(10, 0, 0.0)[None], np.array([7])
        pc = np.stack([corners(10, 0, math.pi / 2), corners(10.5, 0, 0.0)])
        s, g = match_centre_heading(pc, np.array([0.9, 0.5]), gc, ids, 2.0)
        np.testing.assert_array_equal(g, [-1, 7])


class TestCorridor(unittest.TestCase):
    def test_straight_path(self):
        path = np.c_[np.linspace(0, 40, 9), np.zeros(9)]
        got = in_corridor(np.array([[20, 1.5], [20, 2.5], [-10, 0], [45, 0], [41, 1]]), path)
        np.testing.assert_array_equal(got, [True, False, False, False, True])

    def test_stopped_ego_keeps_front_segment(self):
        path = np.zeros((5, 2))
        np.testing.assert_array_equal(in_corridor(np.array([[4, 0], [8, 0], [-1, 0]]), path), [True, False, True])


class TestValStats(unittest.TestCase):
    def test_weights_equal_repeats(self):
        x = np.array([1., 5., 40., 80.])
        a = val_stats(x, np.array([2., 1., 0., 3.]))
        b = val_stats(np.array([1., 1., 5., 80., 80., 80.]))
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
