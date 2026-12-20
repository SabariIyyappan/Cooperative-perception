# -*- coding: utf-8 -*-
"""
AP-gap test A3 (DECISIONS 11): the same plain scenes with three background settings, on the SJSU HPC.
Resumes: finished scenes are skipped. Exits with code 1 if any scene is missing at the end.

  python opencood/tools/idc_v4/plain_ab.py --out_root ../data/idc_v4/plain_ab --port 20010 [--seeds 101 102]
"""
import argparse
import os
import shutil
import subprocess
import sys

from opencood.tools.idc_v3.construct import accept
from opencood.tools.idc_v4 import generate_hpc

TOWNS = ['Town03', 'Town04', 'Town05']
ARMS = {'base': [], 'dense': ['--bg_n', '45', '90'], 'close': ['--bg_close', '15']}
ENV = os.path.join(os.path.dirname(accept.HERE), 'construct', 'env.py')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(101, 121)))
    args = ap.parse_args()
    accept.CARLA['port'] = args.port
    generate_hpc.install()
    missing = []
    for seed in args.seeds:
        town = TOWNS[seed % 3]
        for arm, extra in ARMS.items():
            root = os.path.join(args.out_root, arm)
            scene = os.path.join(root, 'plain_%s_seed%04d' % (town, seed))
            done = scene + '.done'                          # written after the PCD conversion
            for attempt in range(2):
                if os.path.isfile(done):
                    break
                shutil.rmtree(scene, ignore_errors=True)
                generate_hpc.carla_up(restart=attempt > 0)
                try:
                    p = subprocess.run([accept.OPENCDA_PY, ENV, 'plain', '--town', town, '--seed', str(seed),
                                        '--out_root', root, '--port', str(args.port)] + extra,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                                       timeout=1200)
                    rc, out = p.returncode, p.stdout
                except subprocess.TimeoutExpired:
                    rc, out = -9, 'timeout'
                if rc == 0 and os.path.isfile(os.path.join(scene, 'scenario_meta.yaml')):
                    for f in accept.pcd_files([scene]):
                        accept.pcd_convert(f)
                    open(done, 'w').close()
                print(arm, town, seed, 'rc', rc, out.strip().splitlines()[-1] if rc == 0 else out[-1500:], flush=True)
            if not os.path.isfile(done):
                missing.append((arm, seed))
    print('PLAIN FINISHED, missing:', missing, flush=True)
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
