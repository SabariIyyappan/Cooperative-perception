# -*- coding: utf-8 -*-
"""HPC wrapper: a crashed build is rerun in a clean staging folder. Run from CoAlign/:
python -m unittest opencood.tools.idc_v4.tests.test_generate_hpc -v"""
import os
import tempfile
import unittest
from unittest import mock

from opencood.tools.idc_v4 import generate_hpc


class TestRetry(unittest.TestCase):
    def test_crash_rerun_starts_clean(self):
        with tempfile.TemporaryDirectory() as staging:
            stage = os.path.join(staging, 'X1_m011_C3')
            seen = []

            def fake_build(*a, **k):
                seen.append(sorted(os.listdir(stage)) if os.path.isdir(stage) else [])
                if len(seen) == 1:                          # first run crashes after writing part of the scene
                    os.makedirs(os.path.join(stage, '101'))
                    return -11, 'segfault', {}, 1.0
                return 0, '', {}, 1.0
            with mock.patch.object(generate_hpc, '_build', fake_build), \
                    mock.patch.object(generate_hpc, 'carla_up') as up:
                rc = generate_hpc.build('X1', 11100, 'C3', 11, 0, staging)[0]
            self.assertEqual(rc, 0)
            self.assertEqual(seen, [[], []])
            up.assert_called_once_with(restart=True)

    def test_no_rerun_on_defined_codes(self):
        calls = []
        with mock.patch.object(generate_hpc, '_build', lambda *a, **k: calls.append(1) or (3, '', {}, 1.0)):
            self.assertEqual(generate_hpc.build('X1', 11100, 'C1', 11, 0, '/nonexistent')[0], 3)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
