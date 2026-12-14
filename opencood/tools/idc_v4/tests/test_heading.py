# -*- coding: utf-8 -*-
"""Tests for the peer-yaw sweep (brief v4 §12, tests 1-2). Run:
python -m unittest opencood.tools.idc_v4.tests.test_heading"""
import unittest

import numpy as np

from opencood.tools.idc_v4.heading.sweep import pose_to_tfm, turn_frame, self_mask
from opencood.utils.transformation_utils import x_to_world


def world(points, pose):
    m = pose_to_tfm(pose)
    return points[:, :3] @ m[:3, :3].T + m[:3, 3]


class TestTurnFrame(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.pts = np.c_[rng.uniform(-80, 80, (500, 3)), rng.uniform(0, 1, 500)].astype(np.float64)
        self.pose = [120.3, -45.7, 1.9, 1.3, 37.0, -2.1]      # nonzero roll and pitch on purpose

    def test_convention_matches_opencood(self):
        np.testing.assert_allclose(pose_to_tfm(self.pose), x_to_world(self.pose), atol=1e-12)

    def test_world_points_unchanged(self):
        for theta in (15, 90, 135, 180, -60):
            p2, pose2 = turn_frame(self.pts, self.pose, theta)
            self.assertAlmostEqual(pose2[4], self.pose[4] + theta)
            self.assertLess(np.abs(world(p2, pose2) - world(self.pts, self.pose)).max(), 1e-3)
            np.testing.assert_array_equal(p2[:, 3], self.pts[:, 3])      # intensity untouched

    def test_zero_and_full_turn_are_identity(self):
        for theta in (0, 360):
            p2, _ = turn_frame(self.pts, self.pose, theta)
            self.assertLess(np.abs(p2 - self.pts).max(), 1e-9)

    def test_ranges_preserved(self):
        """The circular crop is fair only if a turn keeps each point's horizontal range (flat pose)."""
        flat = [0, 0, 1.9, 0, 10, 0]
        p2, _ = turn_frame(self.pts, flat, 73)
        np.testing.assert_allclose(np.hypot(p2[:, 0], p2[:, 1]), np.hypot(self.pts[:, 0], self.pts[:, 1]), atol=1e-9)

    def test_self_mask(self):
        pts = np.array([[0, 0, 0, 1], [10, 0, 0, 1], [2.5, 1.0, 0, 1]], dtype=float)
        self.assertEqual(len(self_mask(pts)), 1)


if __name__ == '__main__':
    unittest.main()
