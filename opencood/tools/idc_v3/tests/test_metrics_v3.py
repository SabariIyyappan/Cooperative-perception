# -*- coding: utf-8 -*-
"""
Unit tests for metrics_v3 (brief §12 tests 5 and 6).

  python -m unittest opencood.tools.idc_v3.tests.test_metrics_v3 -v      (from CoAlign/)
"""

import math
import unittest

import numpy as np

from opencood.tools.idc_v3.metrics_v3 import aggregate, build_tables, compute, match_centre, voc_ap
from opencood.tools.idc_v3.label_v3 import load_cfg


def corners(x, y, yaw=0.0, l=4.8, w=2.0):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (0.0, 1.5):
        for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2)):
            pts.append([x + dx * c - dy * s, y + dx * s + dy * c, z])
    return np.array(pts)


def bev_iou(a, b):
    from shapely.geometry import Polygon
    pa, pb = Polygon(a[:4, :2]), Polygon(b[:4, :2])
    return pa.intersection(pb).area / pa.union(pb).area


def greedy_iou(pc, ps, gc, gids, thr):
    o = np.argsort(-ps)
    free = list(range(len(gids)))
    out = []
    for i in o:
        ious = [bev_iou(pc[i], gc[k]) for k in free]
        if not ious or max(ious) < thr:
            out.append(-1)
            continue
        k = free.pop(int(np.argmax(ious)))
        out.append(int(gids[k]))
    return ps[o], np.array(out, dtype=np.int64)


def make_frame(key, gt, preds):
    """gt: list of (id, x, y); preds: list of (x, y, score)."""
    gc = np.stack([corners(x, y) for _, x, y in gt]) if gt else np.zeros((0, 8, 3))
    gids = np.array([g[0] for g in gt], dtype=np.int64)
    pc = np.stack([corners(x, y) for x, y, _ in preds]) if preds else np.zeros((0, 8, 3))
    ps = np.array([p[2] for p in preds], dtype=np.float64)
    matches = {}
    for thr in (0.5, 0.7):
        s, g = greedy_iou(pc, ps, gc, gids, thr)
        matches[thr] = {'score': s, 'tp': (g >= 0).astype(np.int8), 'gt_id': g}
    return {'key': key, 'gt_ids': gids, 'gt_corners': gc, 'pred_corners': pc, 'pred_score': ps,
            'matches': matches}


def lab_obj(oid, idc=False, cav=False, hidden=False, n_peers=0, cond='bg', role='other', t_int=math.inf):
    return dict(id=oid, idc=idc, is_cav=cav, hidden=hidden, n_peers=n_peers, cond=cond, role=role, t_int=t_int)


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_cfg()
        cls.crits = ['iou0.5', 'iou0.7', 'cd2.0']

    def run_metrics(self, frames, labels):
        run = {'frames': frames}
        tables, missing = build_tables(run, labels, self.crits, 2.0)
        self.assertEqual(missing, 0)
        per = compute(tables, labels, sorted(tables), self.cfg, self.crits)
        return aggregate(per, sorted(tables), 2.0)

    def test_idcap_equals_ap_when_all_idc(self):
        # brief §12 test 5a
        fr = [make_frame(('s', '000000'), [(1, 0, 0), (2, 20, 0), (3, 40, 0)],
                         [(0.2, 0, 0.9), (20, 5, 0.8), (40.3, 0, 0.6), (60, 0, 0.5)])]
        labels = {'frames': {('s', '000000'): {'time': 0.0, 'objects': [
            lab_obj(i, idc=True, hidden=True, n_peers=1, cond='C1') for i in (1, 2, 3)]}}}
        m = self.run_metrics(fr, labels)
        for c in self.crits:
            self.assertAlmostEqual(m[f'idcap_{c}'], m[f'ap_{c}'])

    def test_non_idc_matches_are_dont_care(self):
        # brief §12 test 5b: only object 1 is IDC; a high-score prediction on non-IDC object 2 must not be an FP
        fr = [make_frame(('s', '000000'), [(1, 0, 0), (2, 20, 0)], [(20, 0, 0.95), (0, 0, 0.5)])]
        labels = {'frames': {('s', '000000'): {'time': 0.0, 'objects': [
            lab_obj(1, idc=True, hidden=True, n_peers=1, cond='C1'), lab_obj(2)]}}}
        m = self.run_metrics(fr, labels)
        self.assertAlmostEqual(m['idcap_iou0.7'], 1.0)
        self.assertAlmostEqual(m['rec_idc_iou0.7'], 1.0)
        # an unmatched prediction above the IDC one is a false positive
        fr = [make_frame(('s', '000000'), [(1, 0, 0), (2, 20, 0)], [(50, 0, 0.95), (0, 0, 0.5)])]
        m = self.run_metrics(fr, labels)
        self.assertAlmostEqual(m['idcap_iou0.7'], 0.5)

    def test_centre_distance_accepts_longitudinal_shift(self):
        # brief §12 test 6: 1 m shift along the box length fails IoU 0.7 but passes centre distance 2 m
        g, p = corners(0, 0), corners(1.0, 0)
        self.assertLess(bev_iou(g, p), 0.7)
        self.assertGreater(bev_iou(g, p), 0.5)
        fr = [make_frame(('s', '000000'), [(1, 0, 0)], [(1.0, 0, 0.9)])]
        labels = {'frames': {('s', '000000'): {'time': 0.0, 'objects': [
            lab_obj(1, idc=True, hidden=True, n_peers=1, cond='C1')]}}}
        m = self.run_metrics(fr, labels)
        self.assertEqual(m['rec_idc_iou0.7'], 0.0)
        self.assertEqual(m['rec_idc_iou0.5'], 1.0)
        self.assertEqual(m['rec_idc_cd2.0'], 1.0)
        _, gid = match_centre(corners(2.5, 0)[None], [0.9], corners(0, 0)[None], np.array([1]), 2.0)
        self.assertEqual(gid[0], -1)

    def test_cwap_weight_one_is_ap_without_cav(self):
        fr = [make_frame(('s', '000000'), [(1, 0, 0), (2, 20, 0)], [(0, 0, 0.9), (30, 0, 0.8), (20, 0, 0.3)])]
        labels = {'frames': {('s', '000000'): {'time': 0.0, 'objects': [
            lab_obj(1, idc=True, hidden=True, n_peers=1, cond='C1'), lab_obj(2)]}}}
        cfg = dict(self.cfg, crit_weights=[1, 10])
        run = {'frames': fr}
        tables, _ = build_tables(run, labels, self.crits, 2.0)
        per = compute(tables, labels, ['s'], cfg, self.crits)
        m = aggregate(per, ['s'], 2.0)
        self.assertAlmostEqual(m['cwap1_iou0.7'], m['ap_iou0.7'])
        self.assertGreaterEqual(m['cwap10_iou0.7'], m['cwap1_iou0.7'])

    def test_voc_ap_perfect_and_empty(self):
        self.assertAlmostEqual(voc_ap([0.9, 0.8], [1, 1], [0, 0], 2), 1.0)
        self.assertEqual(voc_ap([], [], [], 3), 0.0)
        self.assertTrue(math.isnan(voc_ap([], [], [], 0)))

    def test_earliness(self):
        # IDC object 1 with interaction at t = 3.0 s; detected stably from frame 5 (0.5 s) -> lead 2.5 s
        frames, lab = [], {}
        for k in range(30):
            key = ('s', f'{2 * k:06d}')
            preds = [(0, 0, 0.9)] if k >= 5 else []
            frames.append(make_frame(key, [(1, 0, 0)], preds))
            lab[key] = {'time': k * 0.1, 'objects': [lab_obj(1, idc=True, hidden=True, n_peers=1, cond='C1',
                                                             t_int=3.0 - k * 0.1)]}
        m = self.run_metrics(frames, {'frames': lab})
        self.assertAlmostEqual(m['early_med_s'], 2.5, places=6)
        self.assertEqual(m['early_share'], 1.0)


if __name__ == '__main__':
    unittest.main()
