# -*- coding: utf-8 -*-
"""
Unit tests for the IDC gate (implementation.md Section 11, items 1-4 and 6).

  python -m unittest opencood.tools.idc.tests.test_idc -v      (from CoAlign/)

Data-dependent tests skip when OPV2V test or the S0 (visrecall) results are missing.
"""

import itertools
import os
import pickle
import unittest

import numpy as np

from opencood.tools.idc.label_idc import FrameLabeler, shapley
from opencood.tools.idc.planner_pdm import Planner, gt_observation
from opencood.tools.idc.scene_builder import ScenarioData, load_cfg
from opencood.tools.idc.tests.synthetic import make_scene

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
DATA = os.path.join(ROOT, 'dataset', 'OPV2V', 'test')
VISRECALL = os.path.join(ROOT, '..', 'results', 'visrecall')


def plan_and_eval(scene, known, cfg=None):
    P = Planner(cfg or load_cfg())
    prep = P.prepare(scene)
    pl = P.plan(prep, np.asarray(known, dtype=bool))
    return pl, P.evaluate_gt(prep, pl, gt_observation(scene), 30)


class TestPlanner(unittest.TestCase):
    def test_stopped_car_on_path_brakes(self):
        sc = make_scene([dict(id=2, x=30, y=0)])
        pl, ev = plan_and_eval(sc, [True])
        self.assertEqual(pl['decision'], 'brake')
        self.assertFalse(ev['at_fault'])
        pl0, ev0 = plan_and_eval(sc, [False])
        self.assertTrue(ev0['at_fault'])           # blind plan hits it

    def test_empty_road_proceeds(self):
        pl, ev = plan_and_eval(make_scene([]), [])
        self.assertEqual(pl['decision'], 'proceed')
        self.assertFalse(ev['at_fault'])

    def test_far_crossing_car_no_hard_brake(self):
        sc = make_scene([dict(id=3, x=90, y=-20, yaw=np.pi / 2, vy=8.0)])
        pl, ev = plan_and_eval(sc, [True])
        self.assertNotEqual(pl['decision'], 'brake')
        self.assertFalse(ev['at_fault'])

    def test_rear_collision_not_at_fault(self):
        # fast car from behind; a stopped ego is never at fault
        sc = make_scene([dict(id=4, x=-12, y=0, vx=12.0)], ego_speed=0.0, speed_limit=0.1)
        pl, ev = plan_and_eval(sc, [True])
        self.assertFalse(ev['at_fault'])


def vis_record(objs, agents):
    """objs: {id: {agent: n_pts}} -> visibility-pickle record."""
    return {'cav_ids': agents,
            'objects': {i: {'is_cav': False, 'vis': {a: (n, 1.0, ()) for a, n in v.items()}}
                        for i, v in objs.items()}}


class TestCounterfactual(unittest.TestCase):
    def setUp(self):
        self.lab = FrameLabeler(load_cfg())

    def _scene(self, agents):
        sc = make_scene([dict(id=2, x=30, y=0)], K=self.lab.K)
        sc['agents'] = agents
        return sc

    def test_sole_source_in_path_is_idc(self):
        agents = ['1', '7']
        rec = self.lab.label_scene(self._scene(agents), vis_record({2: {'1': 0, '7': 50}}, agents))
        o = rec['objects'][0]
        self.assertEqual(o['cls'], 'sole_source')
        self.assertTrue(o['safety_critical'])
        self.assertTrue(o['idc'])
        self.assertGreater(rec['value_coop'], 0)

    def test_duplicate_needs_both_sources_removed(self):
        agents = ['1', '7', '8']
        rec = self.lab.label_scene(self._scene(agents), vis_record({2: {'1': 0, '7': 50, '8': 40}}, agents))
        o = rec['objects'][0]
        self.assertEqual(o['cls'], 'multi_source')
        self.assertFalse(o['idc'])
        cc = rec['coalition_cost']
        full = cc[('7', '8')]
        # removing one source: object still known, same plan, same cost
        self.assertAlmostEqual(cc[('7',)], full)
        self.assertAlmostEqual(cc[('8',)], full)
        # removing both: the blind plan collides
        self.assertGreater(cc[()], full)
        self.assertTrue(o['safety_critical'])
        self.assertTrue(o['redundant_critical'])

    def test_ego_visible_not_shared(self):
        agents = ['1', '7']
        rec = self.lab.label_scene(self._scene(agents), vis_record({2: {'1': 30, '7': 50}}, agents))
        self.assertEqual(rec['objects'][0]['cls'], 'ego_visible')
        self.assertAlmostEqual(rec['value_coop'], 0.0)


class TestShapley(unittest.TestCase):
    def test_efficiency_and_null_player(self):
        peers = ['a', 'b', 'c', 'd']
        rng = np.random.default_rng(0)
        base = {p: rng.normal() for p in peers}
        base['d'] = 0.0                                    # sees nothing
        values = {}
        for r in range(5):
            for C in itertools.combinations(peers, r):
                C = frozenset(C)
                v = sum(base[p] for p in C)
                if {'a', 'b'} <= C:
                    v += 0.7                               # interaction term
                values[C] = v
        phi = shapley(values, peers)
        self.assertAlmostEqual(sum(phi.values()), values[frozenset(peers)] - values[frozenset()])
        self.assertAlmostEqual(phi['d'], 0.0)
        self.assertAlmostEqual(phi['a'], base['a'] + 0.35)


@unittest.skipUnless(os.path.isdir(DATA), 'OPV2V test split missing')
class TestSceneBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_cfg()
        cls.scen = sorted(os.listdir(DATA))

    def test_fd_velocity_matches_yaml_speed(self):
        rng = np.random.default_rng(303)
        sd = ScenarioData(os.path.join(DATA, self.scen[0]), self.cfg)
        cand = [(i, t) for i in range(len(sd.ids)) for t in range(1, len(sd.timestamps))
                if sd.valid[i, t] and sd.valid[i, t - 1] and sd.yaml_speed[i, t] > 3.0]
        for k in rng.choice(len(cand), size=20, replace=False):
            i, t = cand[k]
            vx, vy, src = sd.velocity(i, t)
            self.assertEqual(src, 'fd')
            self.assertLess(abs(np.hypot(vx, vy) / sd.yaml_speed[i, t] - 1.0), 0.05)

    def test_dt_and_speed_unit(self):
        sd = ScenarioData(os.path.join(DATA, self.scen[0]), self.cfg)
        self.assertTrue(np.allclose(np.diff(sd.time), 0.1))
        e = sd.cav_ids[0]
        ei = sd.id_index[int(e)]
        r = [np.linalg.norm(sd.box[ei, t, :2] - sd.box[ei, t - 1, :2]) / 0.1 / sd.cav_speed[e][t]
             for t in range(1, len(sd.timestamps)) if sd.cav_speed[e][t] > 3]
        self.assertLess(abs(np.median(r) - 1.0), 0.03)      # km/h converted correctly

    @unittest.skipUnless(os.path.isfile(os.path.join(VISRECALL, 'fusion_BA', 'noise_0', 'frames.pkl')),
                         'S0 dumps missing')
    def test_agents_match_dataset(self):
        with open(os.path.join(VISRECALL, 'fusion_BA', 'noise_0', 'frames.pkl'), 'rb') as f:
            run = pickle.load(f)
        want = {tuple(fr['key']): fr['cav_id_list'] for fr in run['frames']}
        for s in self.scen:
            sd = ScenarioData(os.path.join(DATA, s), self.cfg)
            for ti, ts in enumerate(sd.timestamps):
                self.assertEqual(sd.frame_agents(ti), list(want[(s, ts)]), (s, ts))


LABELS = os.path.join(ROOT, '..', 'results', 'idc', 'phase1', 'labels_test.pkl')


@unittest.skipUnless(os.path.isfile(LABELS) and os.path.isdir(VISRECALL), 'labels or S0 dumps missing')
class TestJoinVisrecall(unittest.TestCase):
    def test_recall_matches_visrecall_analyzer(self):
        from opencood.tools.idc.audit_from_visrecall import frame_hits
        from opencood.tools.visrecall.analyze_visrecall import per_object_table
        with open(LABELS, 'rb') as f:
            labels = pickle.load(f)['frames']
        with open(os.path.join(VISRECALL, 'fusion_BA', 'noise_0.4', 'frames.pkl'), 'rb') as f:
            run = pickle.load(f)
        with open(os.path.join(VISRECALL, 'visibility_opv2v_test.pkl'), 'rb') as f:
            vis = pickle.load(f)['frames']
        checked = 0
        for fr in run['frames']:
            key = tuple(fr['key'])
            if key not in labels or checked >= 50:
                continue
            hits = frame_hits(fr, 0.7, 0.2)
            gt = set(fr['gt_ids'].tolist())
            ours = [r['id'] in hits for r in labels[key]['objects'] if r['id'] in gt]
            one = dict(run, frames=[fr])
            rows, _ = per_object_table(one, vis, 'lidar', 3, 0.2, [0.7], False)
            theirs = [h[0.7] for _, _, h in rows]      # analyze_visrecall drops the ego body itself
            self.assertEqual(sorted(ours), sorted(theirs), key)
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == '__main__':
    unittest.main()
