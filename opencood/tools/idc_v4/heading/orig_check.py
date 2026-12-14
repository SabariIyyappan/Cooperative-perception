# -*- coding: utf-8 -*-
"""
Gate GA bug check (brief v4 §6.1). Score the boxes that HEAL's **unmodified** `inference.py --save_npy` wrote for
OPV2V test: the heading error of single-peer cars, binned by the witness's yaw relative to the ego.

- **Frame keys:** HEAL saves `<idx>_pred.npy` (corners, already score-filtered by the config). The idx → (scene, ts)
  map comes from HEAL's own dataset, built in this process.
- **Ground truth:** single-peer cars and their corners come from the visibility labels and a CoAlign dump (ego LiDAR
  frame).

Usage, from `CoAlign/` (conda env `coalign`):
  python -I opencood/tools/idc_v4/heading/orig_check.py --npy_root ../results/idc_v4/GA/heal_orig \
      --models fcooper attfuse disco cobevt --out ../results/idc_v4/GA/orig_check.txt
"""
import argparse
import json
import os
import pickle
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..', 'tools'))
HEAL_ROOT = os.path.join(TOOLS, 'HEAL')
COALIGN = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))


def heal_keys(model_dir, data_dir):
    sys.path.insert(0, HEAL_ROOT)
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.data_utils.datasets import build_dataset
    hypes = load_yaml(os.path.join(model_dir, 'config.yaml'))
    scenes = sorted(s for s in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, s)))
    assign = {s: {c: 'm1' for c in os.listdir(os.path.join(data_dir, s)) if c.lstrip('-').isdigit()} for s in scenes}
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(assign, tmp)
    tmp.close()
    hypes['heter']['assignment_path'] = tmp.name
    hypes['test_dir'] = hypes['validate_dir'] = data_dir
    ds = build_dataset(hypes, visualize=False, train=False)
    folders = [os.path.basename(f.rstrip('/')) for f in ds.scenario_folders]
    keys = []
    for idx in range(len(ds)):
        si = next(i for i, n in enumerate(ds.len_record) if idx < n)
        ti = idx if si == 0 else idx - ds.len_record[si - 1]
        keys.append((folders[si], ds.return_timestamp_key(ds.scenario_database[si], ti)))
    os.unlink(tmp.name)
    sys.path.remove(HEAL_ROOT)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npy_root', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--data_dir', default=os.path.join(COALIGN, 'dataset', 'OPV2V', 'test'))
    ap.add_argument('--vis', default=os.path.join(COALIGN, '..', 'results', 'visrecall', 'visibility_opv2v_test.pkl'))
    ap.add_argument('--dump', default=os.path.join(COALIGN, '..', 'results', 'visrecall', 'fusion_noBA', 'noise_0',
                                                   'frames.pkl'))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    keys = heal_keys(os.path.join(args.npy_root, args.models[0]), os.path.abspath(args.data_dir))
    import importlib.util

    def load(name):     # by path: HEAL's `opencood` package is already imported under the same name
        spec = importlib.util.spec_from_file_location(f'v4_{name}', os.path.join(HERE, f'{name}.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    an, pk = load('analyze'), load('pick_frames')
    fold90, fold180, front_yaw, single_peer_opv2v = an.fold90, an.fold180, an.front_yaw, pk.single_peer_opv2v
    with open(args.vis, 'rb') as f:
        vis = pickle.load(f)['frames']
    with open(args.dump, 'rb') as f:
        dump = {tuple(fr['key']): fr for fr in pickle.load(f)['frames']}

    bins = [(0, 20), (20, 70), (70, 110), (110, 160), (160, 180.01)]
    lines = ['Unmodified HEAL inference.py on OPV2V test; single-peer cars; nearest box within 2 m.',
             'phi_signed = witness yaw relative to ego, 0-180 deg. Errors: folded 0-90 (long axis), signed 0-180.', '']
    for m in args.models:
        npy = os.path.join(args.npy_root, m, 'npy')
        res = {b: [] for b in bins}
        n_frames = 0
        for idx, key in enumerate(keys):
            pf = os.path.join(npy, f'{idx:04d}_pred.npy')
            if key not in dump or key not in vis or not os.path.exists(pf):
                continue
            fr = dump[key]
            cavs = [str(c) for c in fr['cav_id_list']]
            yaw = {c: float(p[4]) for c, p in zip(cavs, fr['lidar_pose'])}
            sp = single_peer_opv2v(vis, key, cavs[0])
            gt = {int(g): c for g, c in zip(fr['gt_ids'], fr['gt_corners'])}
            sp = {i: w for i, w in sp.items() if i in gt and w in yaw}
            if not sp:
                continue
            n_frames += 1
            pred = np.load(pf)
            if len(pred) == 0:
                continue
            pc = pred[:, :4, :2].mean(1)
            for i, w in sp.items():
                d = np.linalg.norm(pc - np.asarray(gt[i])[:4, :2].mean(0), axis=1)
                k = int(np.argmin(d))
                if d[k] > 2.0:
                    continue
                phi = fold180(yaw[w] - yaw[cavs[0]])
                e = front_yaw(pred[k]) - front_yaw(gt[i])
                b = next(b for b in bins if b[0] <= phi < b[1])
                res[b].append((fold90(e), fold180(e)))
        lines.append(f'== {m} ({n_frames} frames with single-peer cars)')
        lines.append(f"{'phi_signed':>12s} {'n':>5s} {'medFold':>8s} {'fold>45':>8s} {'medSign':>8s} {'sign>135':>9s}")
        for b in bins:
            a = np.array(res[b]).reshape(-1, 2)
            if len(a):
                lines.append(f'{b[0]:5.0f}-{b[1]:<6.0f} {len(a):5d} {np.median(a[:, 0]):8.1f} {np.mean(a[:, 0] > 45):8.2f} '
                             f'{np.median(a[:, 1]):8.1f} {np.mean(a[:, 1] > 135):9.2f}')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    with open(args.out, 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    main()
