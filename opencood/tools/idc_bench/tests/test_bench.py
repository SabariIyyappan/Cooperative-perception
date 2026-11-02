# -*- coding: utf-8 -*-
"""
Unit tests for the benchmark (brief Section 11 items 5 and 7; plan Phase A and Track R4).

  python -m unittest opencood.tools.idc_bench.tests.test_bench -v      (from CoAlign/)

The closed-loop test skips when the pilot scenes are missing.
"""

import copy
import os
import pickle
import unittest
from collections import OrderedDict

import numpy as np

from opencood.tools.idc_bench import impairments
from opencood.tools.idc_bench.metrics import stable_onset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..'))
PILOT = os.path.join(ROOT, 'data', 'idc_bench', 'pilot_s')
VIS = os.path.join(ROOT, 'results', 'idc_bench', 'E3', 'visibility_pilot_s.pkl')


class FakeDataset:
    """Three agents (ego '1', peers '2', '3') over two scenes of 5 frames each."""
    len_record = [5, 10]

    def retrieve_base_data(self, idx):
        data = OrderedDict()
        for c, ego in (('1', True), ('2', False), ('3', False)):
            data[c] = {'ego': ego, 'lidar_np': np.full((100, 4), idx, dtype=np.float32),
                       'params': {'lidar_pose': [idx, 0, 0, 0, 0, 0], 'vehicles': {int(c) * 10: idx}}}
        return data


def key_of(idx):
    return ('s0' if idx < 5 else 's1', f'{idx:06d}')


class TestEarliness(unittest.TestCase):
    def test_flicker_not_stable(self):
        self.assertIsNone(stable_onset([True, False, True, False, True, True], 3))
        self.assertEqual(stable_onset([False, True, False, True, True, True], 3), 3)


class TestImpairments(unittest.TestCase):
    def test_target_removes_exactly_sole_source(self):
        ds = impairments.apply(FakeDataset(), 'target', 0, 303, key_of, {key_of(2): {'3'}})
        d = ds.retrieve_base_data(2)
        self.assertEqual(list(d), ['1', '2'])
        self.assertEqual(set(d['1']['params']['vehicles']), {10, 30})      # GT kept: '3''s list merged
        self.assertEqual(list(ds.retrieve_base_data(1)), ['1', '2', '3'])  # no IDC there: nothing removed

    def test_target_rand_matches_count(self):
        ds = impairments.apply(FakeDataset(), 'target_rand', 0, 303, key_of, {key_of(2): {'3'}})
        self.assertEqual(len(ds.retrieve_base_data(2)), 2)

    def test_zero_latency_identical(self):
        a, b = FakeDataset().retrieve_base_data(7), impairments.apply(
            FakeDataset(), 'latency', 0, 303, key_of).retrieve_base_data(7)
        for c in a:
            np.testing.assert_array_equal(a[c]['lidar_np'], b[c]['lidar_np'])

    def test_latency_peers_only_and_scene_clipped(self):
        d = impairments.apply(FakeDataset(), 'latency', 3, 303, key_of).retrieve_base_data(6)
        self.assertEqual(d['1']['params']['lidar_pose'][0], 6)
        self.assertEqual(d['2']['params']['lidar_pose'][0], 5)          # clipped to scene s1's first frame
        self.assertEqual(d['2']['params']['vehicles'], {20: 6})          # GT lists stay current

    def test_loss_share(self):
        d = impairments.apply(FakeDataset(), 'loss', 0.3, 303, key_of).retrieve_base_data(1)
        self.assertEqual(len(d['1']['lidar_np']), 100)
        self.assertTrue(55 <= len(d['2']['lidar_np']) <= 85)


@unittest.skipUnless(os.path.isdir(PILOT) and os.path.exists(VIS), 'pilot scenes not available')
class TestClosedLoop(unittest.TestCase):
    def test_step_equals_open_loop_first_step(self):
        import yaml
        from opencood.tools.idc.planner_pdm import Planner
        from opencood.tools.idc.scene_builder import load_cfg
        from opencood.tools.idc_bench.bench_scene import BenchScenario
        from opencood.tools.idc_bench.closed_loop import Replay, known_mask, setting_cfg
        bench = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'bench_config.yaml')))
        cfg = setting_cfg(load_cfg(None, bench['label_overrides']), 'primary')
        scene = sorted(s for s in os.listdir(PILOT) if s.startswith('s2_'))[0]
        sd = BenchScenario(os.path.join(PILOT, scene), cfg)
        with open(VIS, 'rb') as f:
            vis = {k: v for k, v in pickle.load(f)['frames'].items() if k[0] == scene}
        rep = Replay(sd, cfg)
        s0 = float(rep.route.project(sd.box[rep.ei, 0, None, :2])[0][0])
        v0 = float(sd.cav_speed[sd.cav_ids[0]][0])
        pl, sc, mask = rep.step(0, s0, v0, vis[(scene, sd.timestamps[0])], 'full')
        P = Planner(cfg)
        ref = P.plan(P.prepare(copy.deepcopy(sc)), known_mask(sc, vis[(scene, sd.timestamps[0])], cfg, 'full'))
        self.assertAlmostEqual(pl['s'][1], ref['s'][1], places=6)
        self.assertAlmostEqual(pl['v'][1], ref['v'][1], places=6)


if __name__ == '__main__':
    unittest.main()
