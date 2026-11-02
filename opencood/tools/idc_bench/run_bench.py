# -*- coding: utf-8 -*-
"""
Model inference over OPV2V-format data outside dataset/OPV2V (generated scenes, pilots), with the S0 (visrecall)
sweep's seeding, id-aware matching and dump format (frames.pkl per mode and noise level).

It reuses opencood/tools/visrecall/run_visrecall_sweep.py unchanged except for build_hypes, which here points the
test split at --data_dir. CoAlign's box alignment needs precomputed stage-1 boxes for that data
(--stage1_json); without them only ego_only and fusion_noBA run.

V2X impairments (impairments.py, plan Track R4): --impair {latency,loss,drop,target,target_rand} --level <x>;
target and target_rand need --labels (label_bench.py pickle). The mode folder gets the suffix _<impair><level>.

Usage:
  python opencood/tools/idc_bench/run_bench.py --data_dir ../data/idc_bench/pilot_plain \
      --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 --mode fusion_noBA \
      --noise 0 --out_dir ../results/idc_bench/E2/pilot_plain
  python opencood/tools/idc_bench/run_bench.py ... --impair latency --level 2
"""

import os
import pickle
import sys
from collections import OrderedDict

from opencood.hypes_yaml import yaml_utils
from opencood.tools.idc_bench import impairments
from opencood.tools.visrecall import run_visrecall_sweep, visrecall_utils


def _pop_arg(name):
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    val = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return val


def main():
    data_dir = _pop_arg('--data_dir')
    stage1 = _pop_arg('--stage1_json')
    impair, level, labels = _pop_arg('--impair'), _pop_arg('--level'), _pop_arg('--labels')
    assert data_dir, '--data_dir is required'
    targets = None
    if impair:
        level = float(level or 0)
        if impair.startswith('target'):
            assert labels, f'--impair {impair} needs --labels'
            with open(labels, 'rb') as f:
                targets = impairments.sole_source_peers(pickle.load(f))
        tag = f'_{impair}{level:g}'
        if '--tag' in sys.argv:
            sys.argv[sys.argv.index('--tag') + 1] += tag
        else:
            sys.argv += ['--tag', tag]
        seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 303
    data_dir = os.path.abspath(data_dir)

    def build_hypes(opt, std):
        hypes = yaml_utils.load_yaml(None, opt)
        hypes['validate_dir'] = data_dir
        hypes['test_dir'] = data_dir
        if opt.mode == 'fusion_BA':
            assert stage1, 'fusion_BA on new data needs --stage1_json (precomputed stage-1 boxes)'
            hypes['box_align']['val_result'] = stage1
        else:
            hypes.pop('box_align', None)
        if opt.max_cav is not None:
            hypes['train_params']['max_cav'] = opt.max_cav
        noise = OrderedDict()
        noise['add_noise'] = True
        noise['args'] = {'pos_std': std, 'rot_std': std, 'pos_mean': 0, 'rot_mean': 0}
        hypes['noise_setting'] = noise
        return hypes

    # frames where no agent's LiDAR hits any vehicle have an empty GT list, which the library's
    # generate_gt_bbx cannot handle: skip them in collate (the sweep loop skips None batches)
    orig_build = run_visrecall_sweep.build_dataset

    def build_dataset(*a, **k):
        ds = orig_build(*a, **k)
        if impair:
            impairments.apply(ds, impair, level, seed, lambda i: visrecall_utils.frame_key(ds, i), targets)
        collate = ds.collate_batch_test

        def safe_collate(batch):
            out = collate(batch)
            if out is not None and float(out['ego']['object_bbx_mask'].sum()) == 0:
                safe_collate.skipped += 1
                print(f'skipping frame without GT objects ({safe_collate.skipped} so far)', flush=True)
                return None
            return out
        safe_collate.skipped = 0
        ds.collate_batch_test = safe_collate
        return ds

    run_visrecall_sweep.build_hypes = build_hypes
    run_visrecall_sweep.build_dataset = build_dataset
    run_visrecall_sweep.main()


if __name__ == '__main__':
    main()
