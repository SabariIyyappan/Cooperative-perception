# -*- coding: utf-8 -*-
"""
Suite-level helpers for the v3 audit (Phase 3).

  combine   merge the per-scene caches written by construct/accept.py (<gen>/cache/<scene>.pkl) for the scenes present
            in --suite into
              visibility_suite.pkl   compute_visibility format {'meta', 'frames'}
              labels_v3_suite.pkl    label_v3 format; meta.scenes holds scene metadata for metrics_v3 --group_by
                                     (template, family, target_condition, matched_set, town, occluder_kind,
                                     connected_occluder, map_occluder, n_peers)
              targets_suite.pkl      v2 label format ({'frames': {key: {'objects': [{'idc', 'S'}]}}}) for
                                     idc_bench/run_bench.py --impair target|target_rand
  summary   acceptance table per template and condition from attempts.csv files

Usage:
  python opencood/tools/idc_v3/suite_tools.py combine --suite ../data/idc_v3/pilot_suite \
      --caches ../results/idc_v3/P1/gen/cache ../results/idc_v3/P2/gen/cache --out_dir ../results/idc_v3/P3
  python opencood/tools/idc_v3/suite_tools.py summary --attempts ../results/idc_v3/P1/gen/attempts.csv --out x.csv
"""

import argparse
import csv
import os
import pickle
from collections import defaultdict

import yaml


def combine(args):
    scenes = sorted(s for s in os.listdir(args.suite) if os.path.isfile(os.path.join(args.suite, s,
                                                                                         'scenario_meta.yaml')))
    vis, labels, info, missing = {}, {}, {}, []
    for s in scenes:
        path = next((os.path.join(c, s + '.pkl') for c in args.caches if os.path.isfile(os.path.join(c, s + '.pkl'))),
                    None)
        if path is None:
            missing.append(s)
            continue
        with open(path, 'rb') as f:
            d = pickle.load(f)
        vis.update(d['vis'])
        labels.update(d['labels'])
        m = yaml.safe_load(open(os.path.join(args.suite, s, 'scenario_meta.yaml')))
        info[s] = {k: m.get(k) for k in ('template', 'family', 'target_condition', 'matched_set', 'town', 'nhtsa',
                                         'connected_occluder', 'map_occluder', 'conflict_time_s', 'layout_seed')}
        info[s]['occluder_kind'] = '+'.join(sorted(set(m.get('occluder_kind') or []))) or 'none'
        info[s]['n_peers'] = len(m['roles']['peers']) + sum(1 for o in m['roles']['occluder'] if o['connected'])
        info[s]['type'] = m.get('template')
    if missing:
        print('no cache for', len(missing), 'scenes:', missing[:5])
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'visibility_suite.pkl'), 'wb') as f:
        pickle.dump({'meta': {'source': 'idc_v3 accept caches'}, 'frames': vis}, f)
    with open(os.path.join(args.out_dir, 'labels_v3_suite.pkl'), 'wb') as f:
        pickle.dump({'meta': {'scenes': info, 'source': 'idc_v3 accept caches'}, 'frames': labels}, f)
    tg = {k: {'objects': [{'idc': r['idc'], 'S': list(r['peers'])} for r in fr['objects']]} for k, fr in labels.items()}
    with open(os.path.join(args.out_dir, 'targets_suite.pkl'), 'wb') as f:
        pickle.dump({'frames': tg}, f)
    print('combined %d scenes, %d frames -> %s' % (len(info), len(labels), args.out_dir))


def summary(args):
    rows = []
    for p in args.attempts:
        rows += list(csv.DictReader(open(p)))
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        a = agg[(r['template'], r['condition'])]
        a['attempts'] += 1
        a[r['decision']] += 1
    out = []
    for (t, c), a in sorted(agg.items()):
        rec = a.get('accept', 0)
        out.append({'template': t, 'condition': c, 'attempts': a['attempts'], 'accepted': rec,
                    'rejected': a.get('reject', 0), 'no_layout': a.get('nolayout', 0), 'n/a': a.get('n/a', 0),
                    'errors': a.get('error', 0), 'acceptance': round(rec / a['attempts'], 3)})
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('combine')
    c.add_argument('--suite', required=True)
    c.add_argument('--caches', nargs='+', required=True)
    c.add_argument('--out_dir', required=True)
    s = sub.add_parser('summary')
    s.add_argument('--attempts', nargs='+', required=True)
    s.add_argument('--out', required=True)
    args = ap.parse_args()
    combine(args) if args.cmd == 'combine' else summary(args)


if __name__ == '__main__':
    main()
