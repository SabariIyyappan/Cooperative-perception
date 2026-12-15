# -*- coding: utf-8 -*-
"""
Run HEAL detectors (released OPV2V LiDAR checkpoints, yifanlu/HEAL on Hugging Face) on the benchmark, scored
against exactly the ground truth of an existing run_bench.py dump (plan Track R3).

The CoAlign fork and HEAL both ship a package named `opencood`, so this works in two stages, in separate processes:

  detect   (HEAL code first on sys.path) for every frame of a base dump, run the detector through MDrive's
           tools/perception_runner.PerceptionRunner on the same agents (the dump's cav_id_list: ego first, within
           comm range) and save boxes and scores in the ego LiDAR frame
  merge    (this fork) put those predictions into a copy of the base dump, keep only boxes whose centre lies in the
           base model's evaluation range, recompute matches and AP with the RQ1 matcher, and write
           <out_dir>/<model>_<mode>/noise_0/frames.pkl, which analyze_bench.py reads like any other run

Usage (conda env coalign; HEAL's box_overlaps extension built in place):
  python opencood/tools/idc_bench/run_bench_heal.py detect --detector attfuse --mode fusion \
      --base ../results/idc_bench/E3/dumps/fusion_noBA/noise_0/frames.pkl --data_dir ../data/idc_bench/pilot_s \
      --out ../results/idc_bench/E5/heal_attfuse_fusion.pkl
  python opencood/tools/idc_bench/run_bench_heal.py merge --pred ../results/idc_bench/E5/heal_attfuse_fusion.pkl \
      --base ../results/idc_bench/E3/dumps/fusion_noBA/noise_0/frames.pkl --out_dir ../results/idc_bench/E5/dumps
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'tools'))
HEAL_ROOT = os.path.join(TOOLS, 'HEAL')
MDRIVE_ROOT = os.path.join(TOOLS, 'MDrive')


def read_pcd(path):
    """ASCII or binary PCD (x y z intensity) -> (N, 4) float32."""
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode('ascii', 'ignore').strip()
            header.append(line)
            if line.startswith('DATA'):
                break
        h = {l.split()[0]: l.split()[1:] for l in header if l and not l.startswith('#')}
        n = int(h['POINTS'][0])
        if h['DATA'][0] == 'ascii':
            pts = np.loadtxt(f, dtype=np.float32, max_rows=n, ndmin=2)
        else:
            pts = np.frombuffer(f.read(n * 4 * len(h['FIELDS'])), dtype=np.float32).reshape(n, -1)
    return np.ascontiguousarray(pts[:, :4], dtype=np.float32)


def lidar_pose(data_dir, scene, cav, ts):
    import yaml
    with open(os.path.join(data_dir, scene, cav, ts + '.yaml')) as f:
        txt = f.read()
    try:
        y = yaml.load(txt, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    except yaml.constructor.ConstructorError:     # OPV2V yaml carries numpy tags (local dataset)
        y = yaml.load(txt, Loader=getattr(yaml, 'CLoader', yaml.Loader))
    return [float(v) for v in y['lidar_pose']]


def detect(args):
    sys.path.insert(0, HEAL_ROOT)
    sys.path.append(MDRIVE_ROOT)
    sys.path.append(os.path.join(MDRIVE_ROOT, 'tools'))
    cwd = os.getcwd()
    os.chdir(MDRIVE_ROOT)                       # checkpoint paths in perception_runner are relative to MDrive
    # HEAL's pairwise_t_matrix[i, j] is i -> j; MDrive's runner as shipped fills j -> i (warps peers the wrong way).
    # tools/MDrive/tools/perception_runner.py is patched locally; MDRIVE_PAIRWISE_SHIPPED=1 restores the shipped line.
    os.environ['MDRIVE_PAIRWISE_SHIPPED'] = '1' if args.mdrive_pairwise else '0'
    from perception_runner import PerceptionRunner
    runner = PerceptionRunner(detector=args.detector, score_threshold=args.score_threshold)
    os.chdir(cwd)
    with open(args.base, 'rb') as f:
        base = pickle.load(f)
    preds, t0 = {}, time.time()
    if args.max_frames:
        base['frames'] = base['frames'][::max(1, len(base['frames']) // args.max_frames)][:args.max_frames]
    for i, fr in enumerate(base['frames']):
        scene, ts = fr['key']
        cavs = fr['cav_id_list'] if args.mode == 'fusion' else fr['cav_id_list'][:1]
        lidars = [read_pcd(os.path.join(args.data_dir, scene, str(c), ts + '.pcd')) for c in cavs]
        poses = [lidar_pose(args.data_dir, scene, str(c), ts) for c in cavs]
        det = runner.detect_cooperative(lidars, poses, primary_idx=0, comm_range_m=args.comm_range,
                                        max_cooperators=len(cavs) - 1)
        preds[tuple(fr['key'])] = (det.corners.astype(np.float32), det.scores.astype(np.float32))
        if i % 200 == 0:
            print(f'[{args.detector} {args.mode}] {i}/{len(base["frames"])} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'detector': args.detector, 'mode': args.mode, 'score_threshold': args.score_threshold,
                     'base': os.path.abspath(args.base), 'preds': preds}, f)
    print(f'saved {len(preds)} frames -> {args.out}')


def detect_native(args):
    """As detect, but through HEAL's own dataset, model loader and inference code (opencood/tools/inference.py
    path). On OPV2V test this reproduces the published AttFuse AP@0.7 (0.794); MDrive's runner does not (DECISIONS 11)."""
    import json
    import tempfile
    sys.path.insert(0, HEAL_ROOT)
    import torch
    from torch.utils.data import DataLoader
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.data_utils.datasets import build_dataset
    from opencood.tools import train_utils, inference_utils
    ckpt = os.path.join(MDRIVE_ROOT, 'ckpt', 'heter_baseline', f'{args.detector}_lidaronly')
    hypes = load_yaml(os.path.join(ckpt, 'config.yaml'))
    data_dir = os.path.abspath(args.data_dir)
    scenes = sorted(s for s in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, s)))
    assign = {s: {c: 'm1' for c in os.listdir(os.path.join(data_dir, s)) if c.lstrip('-').isdigit()} for s in scenes}
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(assign, tmp)
    tmp.close()
    hypes['heter']['assignment_path'] = tmp.name
    hypes['test_dir'] = hypes['validate_dir'] = data_dir
    if args.mode == 'ego_only':
        hypes['comm_range'] = 0
    if args.noise:
        hypes['noise_setting'] = {'add_noise': True, 'args': {'pos_std': args.noise, 'rot_std': args.noise,
                                                              'pos_mean': 0, 'rot_mean': 0}}
    np.random.seed(args.seed)
    cwd = os.getcwd()
    os.chdir(HEAL_ROOT)
    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(ckpt, model)
    os.chdir(cwd)
    model = model.cuda().eval()
    ds = build_dataset(hypes, visualize=False, train=False)
    dl = DataLoader(ds, batch_size=1, num_workers=4, collate_fn=ds.collate_batch_test, shuffle=False)
    folders = [os.path.basename(f.rstrip('/')) for f in ds.scenario_folders]

    def key_of(idx):
        si = next(i for i, n in enumerate(ds.len_record) if idx < n)
        ti = idx if si == 0 else idx - ds.len_record[si - 1]
        return folders[si], ds.return_timestamp_key(ds.scenario_database[si], ti)

    if args.impair:
        import importlib.util                  # HEAL's opencood shadows ours on sys.path: load by file
        spec = importlib.util.spec_from_file_location('impairments', os.path.join(os.path.dirname(
            os.path.abspath(__file__)), 'impairments.py'))
        impairments = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(impairments)
        targets = None
        if args.impair.startswith('target'):
            assert args.labels, f'--impair {args.impair} needs --labels'
            with open(args.labels, 'rb') as f:
                targets = impairments.sole_source_peers(pickle.load(f))
        impairments.apply(ds, args.impair, args.level, args.seed, key_of, targets)

    preds, t0 = {}, time.time()
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if args.max_frames and i >= args.max_frames:
                break
            if batch is None:
                continue
            batch = train_utils.to_device(batch, 'cuda')
            out = inference_utils.inference_intermediate_fusion(batch, model, ds)
            b, s = out['pred_box_tensor'], out['pred_score']
            preds[key_of(i)] = ((b.cpu().numpy() if b is not None else np.zeros((0, 8, 3))).astype(np.float32),
                                (s.cpu().numpy() if s is not None else np.zeros(0)).astype(np.float32))
            if i % 200 == 0:
                print(f'[{args.detector} {args.mode} native] {i}/{len(ds)} {time.time() - t0:.0f}s', flush=True)
    os.unlink(tmp.name)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'detector': args.detector, 'mode': args.mode, 'pipeline': 'heal_native',
                     'impair': args.impair, 'level': args.level, 'noise': args.noise, 'seed': args.seed,
                     'base': os.path.abspath(args.base), 'preds': preds}, f)
    print(f'saved {len(preds)} frames -> {args.out}')


def merge(args):
    import torch
    from opencood.tools.visrecall import visrecall_utils
    from opencood.utils import eval_utils
    with open(args.pred, 'rb') as f:
        P = pickle.load(f)
    with open(args.base, 'rb') as f:
        base = pickle.load(f)
    lo_x, lo_y, _, hi_x, hi_y, _ = args.range
    ious = sorted(base['frames'][0]['matches'])
    stat = {iou: {'tp': [], 'fp': [], 'gt': 0, 'score': []} for iou in ious}
    frames = []
    for fr in base['frames']:
        if tuple(fr['key']) not in P['preds']:            # detect run with --max_frames
            continue
        corners, scores = P['preds'][tuple(fr['key'])]
        c = corners.mean(axis=1) if len(corners) else np.zeros((0, 3))
        keep = (c[:, 0] >= lo_x) & (c[:, 0] <= hi_x) & (c[:, 1] >= lo_y) & (c[:, 1] <= hi_y)
        corners, scores = corners[keep], scores[keep]
        gt = torch.from_numpy(fr['gt_corners'])
        pred = torch.from_numpy(corners) if len(corners) else None
        score = torch.from_numpy(scores) if len(scores) else None
        out = dict(fr, pred_corners=corners, pred_score=scores,
                   matches={iou: visrecall_utils.match_with_ids(pred, score, gt, list(fr['gt_ids']), stat, iou)
                            for iou in ious})
        frames.append(out)
    name = f"heal_{P['detector']}_{P['mode']}"
    if P.get('impair'):                                   # same folder naming as run_bench.py
        name += f"_{P['impair']}{P['level']:g}"
    save_dir = os.path.join(args.out_dir, name, f"noise_{P.get('noise', 0) or 0:g}")
    os.makedirs(save_dir, exist_ok=True)
    ap = eval_utils.eval_final_results(stat, save_dir, name)
    with open(os.path.join(save_dir, 'frames.pkl'), 'wb') as f:
        pickle.dump({'mode': name, 'std': 0.0, 'seed': base.get('seed'), 'model_dir': P['detector'],
                     'ap': dict(zip((0.3, 0.5, 0.7), ap)), 'frames': frames}, f)
    print(f'{name}: AP30/50/70 = {ap[0]:.4f}/{ap[1]:.4f}/{ap[2]:.4f} -> {save_dir}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('detect')
    d.add_argument('--detector', required=True, choices=['attfuse', 'fcooper', 'disco', 'cobevt'])
    d.add_argument('--mode', default='fusion', choices=['fusion', 'ego_only'])
    d.add_argument('--base', required=True, help='run_bench.py frames.pkl whose frames and agents are used')
    d.add_argument('--data_dir', required=True)
    d.add_argument('--out', required=True)
    d.add_argument('--score_threshold', type=float, default=0.2)
    d.add_argument('--comm_range', type=float, default=70.0)
    d.add_argument('--max_frames', type=int, default=None, help='first n frames only (smoke checks)')
    d.add_argument('--mdrive_pairwise', action='store_true',
                   help="keep MDrive's (transposed) pairwise transform, to reproduce its runner as shipped")
    n = sub.add_parser('detect_native')
    n.add_argument('--detector', required=True, choices=['attfuse', 'fcooper', 'disco', 'cobevt'])
    n.add_argument('--mode', default='fusion', choices=['fusion', 'ego_only'])
    n.add_argument('--base', required=True)
    n.add_argument('--data_dir', required=True)
    n.add_argument('--out', required=True)
    n.add_argument('--max_frames', type=int, default=None)
    n.add_argument('--impair', default=None, choices=['latency', 'loss', 'drop', 'target', 'target_rand'])
    n.add_argument('--level', type=float, default=0.0)
    n.add_argument('--labels', default=None, help='label pickle (needed for target / target_rand)')
    n.add_argument('--noise', type=float, default=0.0, help='pose noise std (m and deg), as run_bench --noise')
    n.add_argument('--seed', type=int, default=303)
    m = sub.add_parser('merge')
    m.add_argument('--pred', required=True)
    m.add_argument('--base', required=True)
    m.add_argument('--out_dir', required=True)
    m.add_argument('--range', type=float, nargs=6, default=[-140.8, -40, -3, 140.8, 40, 1],
                   help='evaluation range of the base model (CoAlign config cav_lidar_range)')
    args = ap.parse_args()
    {'detect': detect, 'detect_native': detect_native, 'merge': merge}[args.cmd](args)


if __name__ == '__main__':
    main()
