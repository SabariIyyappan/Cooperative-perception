# -*- coding: utf-8 -*-
"""
Controlled peer-yaw sweep (brief v4 §6.2, gate GA). Run HEAL detectors through HEAL's own dataset and
inference, and change only the witness peer's coordinate frame.

Change applied, per frame and rotation angle θ:
- The witness peer's reported pose yaw becomes yaw + θ. Its LiDAR points are re-expressed in that turned frame,
  p' = inv(T') · T · p, so the world-frame points stay identical. Only the peer's own axes turn.
- Every agent's points are cropped to a circle of radius R in its own frame. The circle is invariant under rotation,
  so the crop does not change with θ.
- Ego self-hit points are removed in the original frame before rotating, for the same reason.
- At θ = 0 the predictions equal an unrotated run with the same crop (test 1).

Inputs:
- `--frames`: a pickle `{'items': [(scene, ts, witness_cav_id, [target_gt_ids]), ...]}` from `pick_frames.py`.

Output: a pickle `{theta: {(scene, ts): (pred_corners (N, 8, 3), pred_score (N,))}}`, with boxes in the ego LiDAR
frame.

Usage (conda env `coalign`, from `CoAlign/`):
  python -I opencood/tools/idc_v4/heading/sweep.py --model_dir <dir with config.yaml + .pth> \
      --data_dir dataset/OPV2V/test --frames ../results/idc_v4/GA/frames_opv2v.pkl \
      --out ../results/idc_v4/GA/sweep/fcooper_opv2v.pkl
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
import time

import numpy as np

TOOLS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', 'tools'))
HEAL_ROOT = os.path.join(TOOLS, 'HEAL')


def pose_to_tfm(pose):
    """[x, y, z, roll, yaw, pitch] (degrees) -> 4x4 sensor-to-world. Same convention as OpenCOOD's x_to_world."""
    x, y, z, roll, yaw, pitch = pose
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    cr, sr = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    m = np.identity(4)
    m[:3, 3] = (x, y, z)
    m[0, 0] = cp * cy
    m[0, 1] = cy * sp * sr - sy * cr
    m[0, 2] = -cy * sp * cr - sy * sr
    m[1, 0] = sy * cp
    m[1, 1] = sy * sp * sr + cy * cr
    m[1, 2] = -sy * sp * cr + cy * sr
    m[2, 0] = sp
    m[2, 1] = -cp * sr
    m[2, 2] = cp * cr
    return m


def turn_frame(points, pose, theta):
    """Re-express (N, >=3) sensor points in the same sensor turned by theta (deg) about its yaw -> (points', pose')."""
    new_pose = list(pose)
    new_pose[4] = pose[4] + theta
    m = np.linalg.inv(pose_to_tfm(new_pose)) @ pose_to_tfm(pose)
    out = points.copy()
    out[:, :3] = points[:, :3] @ m[:3, :3].T + m[:3, 3]
    return out, new_pose


def self_mask(points):
    """Drop ego self-hit points (same box as OpenCOOD's mask_ego_points)."""
    keep = ~((points[:, 0] >= -1.95) & (points[:, 0] <= 2.95) & (points[:, 1] >= -1.1) & (points[:, 1] <= 1.1))
    return points[keep]


def wrap_dataset(ds, orig, plan, radius):
    """plan: idx -> (witness id, theta). Sets ds.retrieve_base_data to a wrapper around the original `orig`."""

    def wrapped(idx, *a, **k):
        data = orig(idx, *a, **k)
        for cav, d in data.items():
            pts = self_mask(d['lidar_np'])
            d['lidar_np'] = pts[np.hypot(pts[:, 0], pts[:, 1]) <= radius]
        if idx in plan:
            wit, theta = plan[idx]
            if wit in data and theta != 0:
                p = data[wit]['params']
                pts, new_pose = turn_frame(data[wit]['lidar_np'], [float(v) for v in p['lidar_pose']], theta)
                data[wit]['lidar_np'] = pts.astype(np.float32)
                p['lidar_pose'] = new_pose
                if 'lidar_pose_clean' in p:
                    p['lidar_pose_clean'] = new_pose
        np.random.seed(int(idx))       # HEAL shuffles points next; same shuffle at every theta
        return data

    ds.retrieve_base_data = wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--thetas', type=float, nargs='+', default=list(range(0, 181, 15)))
    ap.add_argument('--radius', type=float, default=102.4)
    ap.add_argument('--max_frames', type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, HEAL_ROOT)
    import torch
    from torch.utils.data import DataLoader, Subset
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.data_utils.datasets import build_dataset
    from opencood.tools import train_utils, inference_utils

    with open(args.frames, 'rb') as f:
        items = pickle.load(f)['items'][:args.max_frames]
    hypes = load_yaml(os.path.join(args.model_dir, 'config.yaml'))
    data_dir = os.path.abspath(args.data_dir)
    scenes = sorted(s for s in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, s)))
    assign = {s: {c: 'm1' for c in os.listdir(os.path.join(data_dir, s)) if c.lstrip('-').isdigit()} for s in scenes}
    tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(assign, tmp)
    tmp.close()
    hypes['heter']['assignment_path'] = tmp.name
    hypes['test_dir'] = hypes['validate_dir'] = data_dir

    cwd = os.getcwd()
    os.chdir(HEAL_ROOT)
    model = train_utils.create_model(hypes)
    epoch, model = train_utils.load_saved_model(os.path.abspath(os.path.join(cwd, args.model_dir)), model)
    os.chdir(cwd)
    model = model.cuda().eval()
    ds = build_dataset(hypes, visualize=False, train=False)
    folders = [os.path.basename(f.rstrip('/')) for f in ds.scenario_folders]

    def key_of(idx):
        si = next(i for i, n in enumerate(ds.len_record) if idx < n)
        ti = idx if si == 0 else idx - ds.len_record[si - 1]
        return folders[si], ds.return_timestamp_key(ds.scenario_database[si], ti)

    index = {key_of(i): i for i in range(len(ds))}
    want = [(index[(s, t)], str(w)) for s, t, w, _ in items if (s, t) in index]
    print(f'model epoch {epoch}; {len(want)}/{len(items)} frames found; thetas {args.thetas}', flush=True)

    out, t0 = {}, time.time()
    orig = ds.retrieve_base_data
    for theta in args.thetas:
        plan = {i: (w, theta) for i, w in want}
        wrap_dataset(ds, orig, plan, args.radius)
        dl = DataLoader(Subset(ds, [i for i, _ in want]), batch_size=1, num_workers=4,
                        collate_fn=ds.collate_batch_test, shuffle=False)
        res = {}
        with torch.no_grad():
            for (i, _), batch in zip(want, dl):
                if batch is None:
                    continue
                batch = train_utils.to_device(batch, 'cuda')
                o = inference_utils.inference_intermediate_fusion(batch, model, ds)
                b, s = o['pred_box_tensor'], o['pred_score']
                res[key_of(i)] = ((b.cpu().numpy() if b is not None else np.zeros((0, 8, 3))).astype(np.float32),
                                  (s.cpu().numpy() if s is not None else np.zeros(0)).astype(np.float32))
        out[theta] = res
        print(f'theta {theta:5.0f}: {len(res)} frames, {time.time() - t0:.0f}s', flush=True)
    os.unlink(tmp.name)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'model_dir': os.path.abspath(args.model_dir), 'epoch': epoch, 'radius': args.radius,
                     'frames': args.frames, 'preds': out}, f)
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
