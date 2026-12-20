# -*- coding: utf-8 -*-
"""Full-split rules (DECISIONS 11): towns, seeds, command line. Run from CoAlign/:
python -m unittest opencood.tools.idc_v4.tests.test_split -v"""
import unittest
from unittest import mock

from opencood.tools.idc_v3.construct import accept

MAIN = ['Town03', 'Town04', 'Town05']


def seeds(template, sets):
    return [accept.TEMPLATE_BASE[template] + 100 * m + k for m in sets for k in range(6)]


class TestSplit(unittest.TestCase):
    def tearDown(self):
        accept.TOWNS[:] = []

    def cmd(self, seed, cond='C1'):
        with mock.patch.object(accept.subprocess, 'run') as run:
            run.return_value = mock.Mock(returncode=3, stdout='', stderr='')
            accept.build('X1', seed, cond, 11, 0, '/nonexistent')
            return run.call_args[0][0]

    def test_default_leaves_town_to_build(self):
        self.assertNotIn('--town', self.cmd(11100))

    def test_main_towns(self):
        accept.TOWNS[:] = MAIN
        for t in accept.TEMPLATE_BASE:
            got = [accept.pick_town(s) for s in seeds(t, range(11, 45))]
            self.assertEqual(set(got), set(MAIN))
            self.assertGreater(min(got.count(x) for x in MAIN), len(got) / 5)

    def test_set_shares_town(self):
        accept.TOWNS[:] = MAIN
        towns = {c: self.cmd(11100, c)[self.cmd(11100, c).index('--town') + 1] for c in accept.COND}
        self.assertEqual(len(set(towns.values())), 1)

    def test_held_out(self):
        accept.TOWNS[:] = ['Town10HD']
        c = self.cmd(16100)
        self.assertEqual(c[c.index('--town') + 1], 'Town10HD')

    def test_seeds_disjoint(self):
        parts = [seeds(t, r) for t in accept.TEMPLATE_BASE for r in (range(1, 11), range(11, 45), range(61, 71))]
        flat = [s for p in parts for s in p]
        self.assertEqual(len(flat), len(set(flat)))


if __name__ == '__main__':
    unittest.main()
