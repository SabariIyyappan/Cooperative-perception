# -*- coding: utf-8 -*-
"""Tests for the tracker (brief v4 §12 test 4: tracker velocities match the logged ones). Run from CoAlign/:
python -m unittest opencood.tools.idc_v4.tests.test_tracker -v"""
import math
import os
import unittest

import numpy as np

from opencood.tools.idc_v4.tracker import Tracker

SCENE = os.path.join(os.path.dirname(__file__), *(['..'] * 5), 'data', 'idc_v3', 'pilot_suite', 'X1_m001_C1')


class TestSynthetic(unittest.TestCase):
    def test_constant_velocity(self):
        tr = Tracker(0.1)
        for k in range(30):
            ids = tr.step([[10 + 1.2 * k, -3 + 0.5 * k]])
        self.assertEqual(ids[0], 0)
        np.testing.assert_allclose(tr.velocity(0), [12.0, 5.0], atol=0.05)

    def test_first_hit_is_static_and_heading_variant(self):
        tr = Tracker(0.1)
        ids = tr.step([[0, 0]])
        np.testing.assert_array_equal(tr.velocity(ids[0]), [0, 0])
        for k in range(1, 20):
            tr.step([[1.0 * k, 0]])
        v = tr.velocity(0, yaw=math.pi / 2, mode='heading')       # box turned 90 deg: motion turns with it
        np.testing.assert_allclose(v, [0, 10.0], atol=0.1)

    def test_crossing_targets_keep_ids(self):
        tr = Tracker(0.1)
        for k in range(40):
            ids = tr.step([[-20 + 1.0 * k, 0.0], [0.0, -20 + 1.0 * k]])
            if k:
                np.testing.assert_array_equal(ids, [0, 1])

    def test_track_dies_after_misses(self):
        tr = Tracker(0.1)
        tr.step([[0, 0]])
        for _ in range(4):
            tr.step(np.zeros((0, 2)))
        self.assertEqual(tr.tracks, [])


@unittest.skipUnless(os.path.isdir(SCENE), 'v3 pilot scene not on disk')
class TestLogged(unittest.TestCase):
    def test_matches_logged_velocities(self):
        """Ground-truth boxes (+ 0.2 m noise) as detections: velocities match the scene's logged ones."""
        from opencood.tools.idc_bench.bench_scene import BenchScenario
        from opencood.tools.idc_v3.label_v3 import load_cfg
        sd = BenchScenario(SCENE, load_cfg())
        dt = float(np.median(np.diff([int(t) for t in sd.timestamps]))) * sd.cfg['dt'] / 2
        rng = np.random.default_rng(0)
        ego = sd.id_index[int(sd.cav_ids[0])]
        tr, err, owner = Tracker(dt), [], {}
        switches = 0
        for ti in range(len(sd.timestamps)):
            rows = [i for i in range(len(sd.ids)) if sd.valid[i, ti] and i != ego]
            ids = tr.step(sd.box[rows, ti, :2] + rng.normal(0, 0.2, (len(rows), 2)))
            for i, t in zip(rows, ids):
                switches += owner.get(i, t) != t
                owner[i] = t
                if ti >= 10:
                    vx, vy = sd.box[i, ti, :2] - sd.box[i, ti - 1, :2]
                    err.append(np.linalg.norm(tr.velocity(t) - np.array([vx, vy]) / dt))
        self.assertEqual(switches, 0)
        self.assertLess(float(np.median(err)), 0.5)
        self.assertLess(float(np.percentile(err, 90)), 1.5)


if __name__ == '__main__':
    unittest.main()
