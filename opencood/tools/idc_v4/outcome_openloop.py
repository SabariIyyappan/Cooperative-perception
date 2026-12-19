# -*- coding: utf-8 -*-
"""
Open-loop driving outcomes for RQ1 (plan weeks 2-3). For every labelled frame of a v3 scene, the planner plans from
one system's view of the world, and the plan is rolled against the ground-truth future (planner_pdm.evaluate_gt).

Systems:
- **Detection systems:** a dump (`<dumps>/<model>/noise_0/frames.pkl`). Detections with score >= 0.2 go into the
  world frame. Velocities come from `tracker.Tracker` (variant `track` or `heading`, DECISIONS §6), never from
  ground truth.
  - With fusion, peer CAVs send their own state (BSM): the detections matched (2 m) to a CAV are replaced by its
    reported box and velocity, as in v2 E7.
  - Detections of the ego's own body are dropped.
- **Oracles:** `oracle_full` (every ground-truth object, true velocity) and `oracle_ego` (only objects the ego
  sees, ego_pts >= 3, plus BSM peers).

Per-frame output rows (one CSV per run):
- `at_fault`, `af_conflict` (at fault with the scene's conflict car), `ttc_conflict_lt` (TTC with it < 1.5 s);
- `hard_brake` (mean acceleration over the decision window < -4 m/s^2 while oracle_full does not brake that hard);
- `decision`, `oracle_decision`;
- the conflict car's label in this frame (`conflict_idc`, `conflict_t_int`), the scene's condition and template.

Usage (from CoAlign/, env coalign):
  python opencood/tools/idc_v4/outcome_openloop.py --data_dir ../data/idc_v3/pilot_suite \
      --labels ../results/idc_v3/P3/labels_v3_suite.pkl --dumps ../results/idc_v3/P3/dumps \
      --systems oracle_full oracle_ego fusion_noBA heal_fcooper_fusion --variant track --planner pdm \
      --out ../results/idc_v4/openloop/pilot_track_pdm.csv --workers 6
"""
import argparse
import csv
import os
import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from opencood.tools.idc.planner_pdm import Planner, gt_observation
from opencood.tools.idc_bench.bench_scene import BenchScenario
from opencood.tools.idc_v3.label_v3 import load_cfg, role_map
from opencood.tools.idc_v3.metrics_v3 import match_centre
from opencood.tools.idc_v4.tracker import Tracker
from opencood.utils.box_utils import corner_to_center
from opencood.utils.transformation_utils import x_to_world

HARD_BRAKE = -4.0
ORACLES = ('oracle_full', 'oracle_ego')
ROT_ORACLES = ('oracle_full_trk_rot', 'oracle_full_trk_rotv', 'oracle_full_trk_rotfc')   # DECISIONS §12
TRACKED_ORACLES = ('oracle_full_trk',) + ROT_ORACLES   # true boxes, velocities from the tracker (isolates tracker lag)
ROT_DUMP = 'heal_fcooper_fusion'         # source of the heading errors of oracle_full_trk_rotfc


def turn_single_peer(system, boxes, ids, lab, yaw_of, conflict, fr, thr, radius):
    """Turn the true boxes of cars hidden from the ego and seen by one peer, as the frame-dependent models do."""
    info = {o['id']: o for o in lab['objects']}
    err = {}
    if system.endswith('rotfc') and fr is not None:
        true = dict(zip(ids, boxes[:, 2]))
        err = {int(g): b[2] - true[int(g)] for b, g in zip(*det_world(fr, thr, radius)) if int(g) in true}
    boxes = boxes.copy()
    for k, i in enumerate(ids):
        o = info.get(i)
        if o is None or o['is_cav'] or not o['hidden'] or len(o['peers']) != 1:
            continue
        if system.endswith('rotv') and i not in conflict:
            continue
        boxes[k, 2] += err.get(i, -(yaw_of(int(o['peers'][0])) - yaw_of(None)))
    return boxes


def det_world(fr, thr, radius):
    """Detections of one dump frame -> world boxes (M, 5) [x, y, yaw, hl, hw] and matched GT id (or -1)."""
    s, gid = match_centre(fr['pred_corners'], fr['pred_score'], fr['gt_corners'], fr['gt_ids'], radius)
    order = np.argsort(-np.asarray(fr['pred_score']).reshape(-1))
    corners = np.asarray(fr['pred_corners']).reshape(-1, 8, 3)[order]
    keep = s >= thr
    corners, gid = corners[keep], gid[keep]
    if not len(corners):
        return np.zeros((0, 5)), np.zeros(0, dtype=np.int64)
    T = x_to_world(fr['lidar_pose_clean'][0])
    cw = (np.c_[corners.reshape(-1, 3), np.ones(len(corners) * 8)] @ T.T)[:, :3].reshape(-1, 8, 3)
    c7 = corner_to_center(cw, order='lwh')
    return np.c_[c7[:, 0], c7[:, 1], c7[:, 6], c7[:, 3] / 2, c7[:, 4] / 2], gid


def objects_of(boxes, vels, ids):
    n = len(ids)
    return {'ids': np.array(ids, dtype=np.int64), 'is_cav': np.zeros(n, dtype=bool),
            'box0': np.array(boxes, dtype=np.float64).reshape(n, 5),
            'vel0': np.array(vels, dtype=np.float64).reshape(n, 2), 'vel_src': np.array(['sys'] * n),
            'row': np.arange(n)}


def run_scene(job):
    scen_dir, systems, frames, labels, variant, planner_kind = job
    cfg = load_cfg(overrides={'planner': planner_kind})
    thr, radius = cfg['score_thresh'], cfg['centre_dist_m']
    sd = BenchScenario(scen_dir, cfg)
    roles = role_map(sd.meta)
    conflict = {i for i, r in roles.items() if r == 'conflict'}
    P = Planner(cfg)
    H = int(round(cfg['horizon_s'] / cfg['dt']))
    cap = int(round(cfg['ttc_cap_s'] / cfg['dt']))
    K = max(H + cap, P.n + max(cfg['planner_ttc_steps']))
    m_acc = int(round(cfg['decision_window_s'] / cfg['dt']))
    ti_of = {ts: i for i, ts in enumerate(sd.timestamps)}
    lab_ts = sorted(ts for (s, ts) in labels if s == sd.name and ts in ti_of)
    cache = {}

    def base(ts):
        if ts not in cache:
            scene = sd.build_frame(ti_of[ts], K=K)
            prep = P.prepare(scene)
            pl = P.plan(prep, np.ones(len(scene['objects']['ids']), dtype=bool))
            cache[ts] = (scene, pl, gt_observation(scene))
        return cache[ts]

    def accel(pl):
        return (pl['v'][m_acc] - pl['v'][0]) / (m_acc * cfg['dt'])

    out = []
    for system in systems:
        tracker = Tracker(sd.dt)
        frs = {} if system in ORACLES + TRACKED_ORACLES else {fr['key'][1]: fr for fr in frames.get(system, [])}
        if system in ORACLES:
            steps = lab_ts
        elif system in TRACKED_ORACLES:
            steps = sorted(ti_of)
        else:
            steps = sorted(ts for ts in frs if ts in ti_of)
        for ts in steps:
            lab = labels.get((sd.name, ts))
            if system in ORACLES:
                if lab is None:
                    continue
                scene, oracle, gobs = base(ts)
                ob = scene['objects']
                if system == 'oracle_full':
                    known = np.ones(len(ob['ids']), dtype=bool)
                else:
                    seen = {o['id'] for o in lab['objects'] if not o['hidden'] or o['is_cav']}
                    known = np.array([int(i) in seen for i in ob['ids']], dtype=bool)
                prep = P.prepare(scene)
                pl = P.plan(prep, known)
            else:
                if system in TRACKED_ORACLES:
                    ti = ti_of[ts]
                    cavs = [int(c) for c in sd.cav_ids]
                    rows_ = [i for i in range(len(sd.ids)) if sd.valid[i, ti] and int(sd.ids[i]) not in cavs]
                    boxes = sd.box[rows_, ti].reshape(-1, 5)
                    bsm = len(cavs) > 1
                    if system in ROT_ORACLES and lab is not None:
                        boxes = turn_single_peer(
                            system, boxes, [int(sd.ids[i]) for i in rows_], lab,
                            lambda c: sd.box[sd.id_index[cavs[0] if c is None else c], ti, 2], conflict,
                            {f['key'][1]: f for f in frames.get(ROT_DUMP, [])}.get(ts), thr, radius)
                else:
                    fr = frs[ts]
                    boxes, gid = det_world(fr, thr, radius)
                    cavs = [int(c) for c in fr['cav_id_list']]
                    bsm = len(cavs) > 1 and not system.endswith('ego_only') and system != 'ego_only'
                    drop = set(cavs) if bsm else {cavs[0]}
                    eb = sd.box[sd.id_index[cavs[0]], ti_of[ts]]
                    keep = np.array([int(g) not in drop and np.hypot(*(b[:2] - eb[:2])) >= eb[3]
                                     for b, g in zip(boxes, gid)], dtype=bool)
                    boxes = boxes[keep] if len(boxes) else boxes
                tids = tracker.step(boxes[:, :2])
                if lab is None:
                    continue                    # tracked, but not planned (no ground-truth future)
                scene, oracle, gobs = base(ts)
                vels = [tracker.velocity(t, b[2], variant) for t, b in zip(tids, boxes)]
                bx, vx, ids = list(boxes), vels, [-1 - k for k in range(len(boxes))]
                if bsm:
                    row = {int(o): j for j, o in enumerate(scene['objects']['ids'])}
                    for c in cavs[1:]:
                        if c in row:
                            bx.append(scene['objects']['box0'][row[c]])
                            vx.append(scene['objects']['vel0'][row[c]])
                            ids.append(c)
                sc = dict(scene)
                sc['objects'] = objects_of(bx, vx, ids)
                prep = P.prepare(sc)
                pl = P.plan(prep, np.ones(len(ids), dtype=bool))
            ev = P.evaluate_gt(prep, pl, gobs, H)
            lo = {o['id']: o for o in lab['objects']}
            cobj = [lo[c] for c in conflict if c in lo]
            out.append({
                'system': system, 'variant': variant, 'planner': planner_kind, 'scene': sd.name, 'ts': ts,
                'time': lab['time'], 'template': sd.meta.get('template'), 'cond': sd.meta.get('target_condition'),
                'at_fault': int(ev['at_fault']), 'af_conflict': int(bool(conflict & ev['at_fault_ids'])),
                'ttc_conflict_lt': int(any(ev['min_ttc'].get(c, np.inf) < cfg['ttc_threshold_s'] for c in conflict)),
                'hard_brake': int(accel(pl) < HARD_BRAKE and accel(oracle) >= HARD_BRAKE),
                'decision': pl['decision'], 'oracle_decision': oracle['decision'],
                'conflict_idc': int(any(o['idc'] for o in cobj)),
                'conflict_t_int': min([o['t_int'] for o in cobj], default=np.inf)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--dumps', required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--variant', choices=['track', 'heading'], default='track')
    ap.add_argument('--planner', choices=['pdm', 'idm'], default='pdm')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    with open(args.labels, 'rb') as f:
        labels = pickle.load(f)['frames']
    frames = defaultdict(lambda: defaultdict(list))         # scene -> system -> frames
    dumps = set(args.systems) | ({ROT_DUMP} if 'oracle_full_trk_rotfc' in args.systems else set())
    for s in sorted(dumps):
        if s in ORACLES + TRACKED_ORACLES:
            continue
        with open(os.path.join(args.dumps, s, 'noise_0', 'frames.pkl'), 'rb') as f:
            for fr in pickle.load(f)['frames']:
                frames[fr['key'][0]][s].append(fr)
    scenes = sorted({k[0] for k in labels})
    if args.scenes:
        scenes = [s for s in scenes if s in args.scenes]
    jobs = [(os.path.join(args.data_dir, s), args.systems, dict(frames[s]),
             {k: v for k, v in labels.items() if k[0] == s}, args.variant, args.planner) for s in scenes]
    rows = []
    with Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(run_scene, jobs)):
            rows += part
            if k % 20 == 0:
                print(f'{k + 1}/{len(jobs)} scenes', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows -> {args.out}')


if __name__ == '__main__':
    main()
