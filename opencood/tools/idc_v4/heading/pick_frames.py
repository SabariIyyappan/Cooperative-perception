# -*- coding: utf-8 -*-
"""
Select frames for the peer-yaw sweep (brief v4 §6.2): frames with at least one single-peer car, i.e. one the ego
does not see (fewer than 3 points) and exactly one other agent sees (3 or more points).

Output pickle: `{'items': [(scene, ts, witness, [target ids]), ...], 'gt': {(scene, ts): {id: (8, 3) corners}}}`.
- Each frame has one witness: the agent that is the sole source of the most cars in that frame.
- `targets` are the cars whose sole source is that witness.
- Corners are in the ego LiDAR frame, taken from a CoAlign dump of the same data.

Usage, from `CoAlign/`:
  python opencood/tools/idc_v4/heading/pick_frames.py opv2v --vis ../results/visrecall/visibility_opv2v_test.pkl \
      --dump ../results/visrecall/fusion_noBA/noise_0/frames.pkl --n 200 --out ../results/idc_v4/GA/frames_opv2v.pkl
  python opencood/tools/idc_v4/heading/pick_frames.py v3 --labels ../results/idc_v3/P3/labels_v3_suite.pkl \
      --dump ../results/idc_v3/P3/dumps/fusion_noBA/noise_0/frames.pkl --n 250 --out ../results/idc_v4/GA/frames_v3.pkl
"""
import argparse
import os
import pickle
from collections import Counter

import numpy as np

TAU = 3


def single_peer_opv2v(vis_frames, key, ego):
    """id -> witness for single-peer cars in one OPV2V frame."""
    out = {}
    for oid, o in vis_frames[key]['objects'].items():
        if o['is_cav']:
            continue
        if o['vis'].get(ego, (0,))[0] >= TAU:
            continue
        seers = [c for c, v in o['vis'].items() if c != ego and v[0] >= TAU]
        if len(seers) == 1:
            out[int(oid)] = seers[0]
    return out


def single_peer_v3(label_frame):
    """id -> witness for IDC (C1) cars in one v3 frame."""
    return {int(r['id']): str(r['peers'][0]) for r in label_frame['objects']
            if r['idc'] and len(r['peers']) == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', choices=['opv2v', 'v3'])
    ap.add_argument('--vis')
    ap.add_argument('--labels')
    ap.add_argument('--dump', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=303)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    with open(args.dump, 'rb') as f:
        frames = pickle.load(f)['frames']
    if args.source == 'opv2v':
        with open(args.vis, 'rb') as f:
            vis = pickle.load(f)['frames']
    else:
        with open(args.labels, 'rb') as f:
            lab = pickle.load(f)['frames']

    cand = []
    for fr in frames:
        key = tuple(fr['key'])
        cavs = [str(c) for c in fr['cav_id_list']]
        if args.source == 'opv2v':
            if key not in vis:
                continue
            sp = single_peer_opv2v(vis, key, cavs[0])
        else:
            if key not in lab:
                continue
            sp = single_peer_v3(lab[key])
        in_dump = {int(g): c for g, c in zip(fr['gt_ids'], fr['gt_corners'])}
        sp = {i: w for i, w in sp.items() if i in in_dump and w in cavs}
        if not sp:
            continue
        wit = Counter(sp.values()).most_common(1)[0][0]
        tgt = sorted(i for i, w in sp.items() if w == wit)
        cand.append((key[0], key[1], wit, tgt, {i: in_dump[i] for i in tgt}))

    rng = np.random.default_rng(args.seed)
    if len(cand) > args.n:
        cand = [cand[i] for i in sorted(rng.choice(len(cand), args.n, replace=False))]
    items = [(s, t, w, tg) for s, t, w, tg, _ in cand]
    gt = {(s, t): g for s, t, _, _, g in cand}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'source': args.source, 'items': items, 'gt': gt}, f)
    n_obj = sum(len(x[3]) for x in items)
    print(f'{args.source}: {len(items)} frames, {n_obj} single-peer cars, '
          f'{len({x[0] for x in items})} scenes -> {args.out}')


if __name__ == '__main__':
    main()
