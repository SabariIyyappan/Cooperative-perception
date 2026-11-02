# -*- coding: utf-8 -*-
"""
V2X impairments for benchmark inference (plan Track R4, brief E6), applied by wrapping a dataset's
retrieve_base_data; library code is unchanged. run_bench.py applies them with --impair <kind> --level <x>.

  latency      every peer's LiDAR and LiDAR pose come from `level` frames earlier (same scene; clipped to its
               first frame). The ego's data is current.
  loss         a random share `level` of each peer's LiDAR points is dropped (a stated proxy for lost packets of
               shared features: feature-level loss would need library edits)
  drop         each peer is removed with probability `level`
  target       every peer that is the sole source of an IDC object in this frame (labels) is removed
  target_rand  the same number of peers as `target` removes in this frame, chosen at random among all peers
               (count-matched control for `target`)
Pose noise stays the existing --noise sweep.

The ground truth must not change with the impairment: the library builds it from every agent's `vehicles` list, so
a removed peer's list is merged into the ego's before the peer is dropped. All randomness is seeded per
(seed, frame index).
"""

import numpy as np

KINDS = ('latency', 'loss', 'drop', 'target', 'target_rand')


def sole_source_peers(labels):
    """(scene, ts) -> set of peer ids that are the sole source of an IDC object in that frame."""
    out = {}
    for key, fr in labels['frames'].items():
        s = {str(r['S'][0]) for r in fr['objects'] if r['idc'] and len(r['S']) == 1}
        if s:
            out[key] = s
    return out


def _drop(data, cav):
    ego = next(c for c, d in data.items() if d['ego'])
    merged = dict(data[ego]['params']['vehicles'])
    for vid, v in data[cav]['params']['vehicles'].items():
        merged.setdefault(vid, v)
    data[ego]['params'] = dict(data[ego]['params'], vehicles=merged)
    del data[cav]


def apply(dataset, kind, level, seed, key_of, targets=None):
    """Wrap dataset.retrieve_base_data in place. key_of(idx) -> (scene, ts); targets from sole_source_peers."""
    assert kind in KINDS, kind
    orig = dataset.retrieve_base_data

    def scene_start(idx):
        starts = [0] + list(dataset.len_record[:-1])
        return max(s for s in starts if s <= idx)

    def wrapped(idx, *a, **k):
        data = orig(idx, *a, **k)
        rng = np.random.default_rng([seed, int(idx)])
        peers = [c for c, d in data.items() if not d['ego']]
        if kind == 'latency' and level > 0:
            old = orig(max(idx - int(level), scene_start(idx)), *a, **k)
            for c in peers:
                if c in old:
                    data[c]['params'] = dict(data[c]['params'], lidar_pose=old[c]['params']['lidar_pose'])
                    data[c]['lidar_np'] = old[c]['lidar_np']
        elif kind == 'loss' and level > 0:
            for c in peers:
                pts = data[c]['lidar_np']
                data[c]['lidar_np'] = pts[rng.random(len(pts)) >= level]
        elif kind == 'drop':
            for c in peers:
                if rng.random() < level:
                    _drop(data, c)
        elif kind in ('target', 'target_rand'):
            tgt = [c for c in peers if c in (targets or {}).get(key_of(idx), set())]
            if kind == 'target_rand' and tgt:
                tgt = list(rng.choice(peers, size=len(tgt), replace=False))
            for c in tgt:
                _drop(data, c)
        return data

    dataset.retrieve_base_data = wrapped
    return dataset
