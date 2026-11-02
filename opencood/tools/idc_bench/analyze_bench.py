# -*- coding: utf-8 -*-
"""
Gate G1 tables for generated scenes (brief Sections 7-8), from label_bench.py labels and run_bench.py dumps.

Per scenario type and hazard / benign:
  existence   scenes, scenes with >= 1 IDC object, IDC instances and events, share of IDC that are the staged
              hazard, frames with IDC by time-to-conflict bin
  oracle      ground-truth at-fault rate of full-scene vs ego-only plans (frames and scenes), cost gap
  detection   per model dump: AP@0.5/0.7, recall of all / sole-source / IDC objects (score >= 0.2)
  driving     detection-driven plans (E7 procedure) evaluated on ground truth: at-fault rate, unsafe w.r.t.
              IDC objects, and on benign twins the false-alarm rate (hard brake below hard_brake_mps2 while
              the oracle full-scene plan does not)
Intervals are 95 % bootstrap over scenes.

Usage:
  python opencood/tools/idc_bench/analyze_bench.py --labels ../results/idc_bench/E3/labels_pilot_s.pkl \
      --dumps ../results/idc_bench/E3/dumps --data_dir ../data/idc_bench/pilot_s --out_dir ../results/idc_bench/E3
  # sensitivity: --exclude_invalid ../results/idc_bench/E3/validation.csv --out_dir ../results/idc_bench/E3_valid_only
"""

import argparse
import csv
import os
import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import yaml

from opencood.tools.idc.analyze_idc import events
from opencood.tools.idc.audit_from_visrecall import ap_of, det_scene, frame_hits
from opencood.tools.idc.planner_pdm import Planner, gt_observation
from opencood.tools.idc_bench.bench_scene import BenchScenario
from opencood.tools.visrecall.analyze_visrecall import bootstrap, load_runs

TTC_BINS = [(4, 3), (3, 2), (2, 1)]


def group_of(L, scene):
    s = L['meta']['scenes'][scene]
    return s['type'], ('benign' if s['benign'] else 'hazard')


def boot(fn, scenes, n, rng):
    lo, hi = bootstrap(fn, sorted(scenes), n, rng)
    return fn(sorted(scenes)), lo, hi


# ------------------------------------------------------------------ existence / oracle
def existence_rows(L, rng, n_boot):
    frames = L['frames']
    cfg = L['meta']['cfg']
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    inst = defaultdict(set)
    for (scene, ts), fr in frames.items():
        g = group_of(L, scene)
        c = per[g][scene]
        c['frames'] += 1
        c['full_af'] += fr['full']['at_fault']
        c['ego_af'] += fr['ego_only']['at_fault']
        c['full_af_any'] = max(c['full_af_any'], fr['full']['at_fault'])
        c['ego_af_any'] = max(c['ego_af_any'], fr['ego_only']['at_fault'])
        c['cost_gap'] += fr['ego_only']['cost'] - fr['full']['cost']
        for r in fr['objects']:
            if r['is_cav'] and cfg.get('exclude_agent_bodies', True):
                continue
            c['sole'] += r['cls'] == 'sole_source'
            if r['idc']:
                c['idc'] += 1
                c['idc_hazard'] += r['role'] == 'hazard'
                inst[g].add((scene, ts, r['id']))
                for hi_, lo_ in TTC_BINS:
                    if lo_ <= fr['time_to_conflict'] < hi_:
                        c[f'idc_ttc_{hi_}_{lo_}'] += 1
            c['redundant'] += r['redundant_critical']
            if r['role'] == 'hazard':
                c['hazard_frames'] += 1
                c['hazard_sole'] += r['cls'] == 'sole_source'
                c['hazard_unavailable'] += r['cls'] == 'unavailable'
                c['hazard_safety_critical'] += r['safety_critical']
    rows = []
    for (ty, kind), sc in sorted(per.items()):
        S = sorted(sc)
        tot = lambda k, s=S: sum(sc[x][k] for x in s)
        share_idc = lambda s: np.mean([sc[x]['idc'] > 0 for x in s])
        rate = lambda a, b: (lambda s: tot(a, s) / tot(b, s) if tot(b, s) else float('nan'))
        gap = lambda s: rate('ego_af', 'frames')(s) - rate('full_af', 'frames')(s)
        gap_sc = lambda s: np.mean([sc[x]['ego_af_any'] for x in s]) - np.mean([sc[x]['full_af_any'] for x in s])
        v, lo, hi = boot(share_idc, S, n_boot, rng)
        g, glo, ghi = boot(gap, S, n_boot, rng)
        gs, gslo, gshi = boot(gap_sc, S, n_boot, rng)
        row = {'type': ty, 'kind': kind, 'scenes': len(S), 'frames': int(tot('frames')),
               'scenes_with_idc': int(sum(sc[x]['idc'] > 0 for x in S)), 'share_scenes_idc': v,
               'share_ci_lo': lo, 'share_ci_hi': hi, 'idc': int(tot('idc')), 'idc_events': events(inst[(ty, kind)]),
               'idc_that_are_hazard': int(tot('idc_hazard')), 'redundant_critical': int(tot('redundant')),
               'sole_source': int(tot('sole')),
               'hazard_sole_share': tot('hazard_sole') / tot('hazard_frames') if tot('hazard_frames') else np.nan,
               'hazard_unavailable_share': tot('hazard_unavailable') / tot('hazard_frames') if tot('hazard_frames') else np.nan,
               'hazard_safety_critical_frames': int(tot('hazard_safety_critical')),
               'full_at_fault_rate': rate('full_af', 'frames')(S), 'ego_only_at_fault_rate': rate('ego_af', 'frames')(S),
               'coop_reduction_frames': g, 'coop_red_ci_lo': glo, 'coop_red_ci_hi': ghi,
               'full_at_fault_scenes': float(np.mean([sc[x]['full_af_any'] for x in S])),
               'ego_only_at_fault_scenes': float(np.mean([sc[x]['ego_af_any'] for x in S])),
               'coop_reduction_scenes': gs, 'coop_red_sc_lo': gslo, 'coop_red_sc_hi': gshi,
               'mean_cost_gap': tot('cost_gap') / tot('frames')}
        for hi_, lo_ in TTC_BINS:
            row[f'idc_ttc_{hi_}_{lo_}s'] = int(tot(f'idc_ttc_{hi_}_{lo_}'))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ detection
def detection_rows(L, runs, rng, n_boot, score_thresh, iou=0.7):
    rows = []
    for (mode, std), run in sorted(runs.items()):
        grp = defaultdict(lambda: {'stats': defaultdict(lambda: {'score': [], 'tp': [], 'gt': 0}),
                                   'cnt': defaultdict(lambda: defaultdict(lambda: [0, 0]))})
        for fr in run['frames']:
            key = tuple(fr['key'])
            if key not in L['frames']:
                continue
            scene = key[0]
            G = grp[group_of(L, scene)]
            m = fr['matches'][iou]
            st = G['stats'][scene]
            st['score'] += m['score'].tolist()
            st['tp'] += m['tp'].tolist()
            st['gt'] += len(fr['gt_ids'])
            hits = frame_hits(fr, iou, score_thresh)
            gt_ids = set(fr['gt_ids'].tolist())
            for r in L['frames'][key]['objects']:
                if r['is_cav']:
                    continue
                tags = ['all', r['cls']] + (['idc'] if r['idc'] else []) + (['hazard'] if r['role'] == 'hazard' else [])
                for t in tags:
                    c = G['cnt'][scene][t]
                    if r['id'] in gt_ids:
                        c[0] += 1
                        c[1] += r['id'] in hits
                    elif t in ('idc', 'hazard'):
                        G['cnt'][scene][t + '_outside_range'][0] += 1
        for (ty, kind), G in sorted(grp.items()):
            S = sorted(G['stats'])
            row = {'model': mode, 'noise': std, 'type': ty, 'kind': kind, 'iou': iou}
            a, lo, hi = boot(lambda s: ap_of(G['stats'], s, iou), S, min(n_boot, 300), rng)
            row.update({'AP': a, 'AP_lo': lo, 'AP_hi': hi})
            for t in ('all', 'sole_source', 'multi_source', 'idc', 'hazard'):
                def rec(s, t=t):
                    n = sum(G['cnt'][x][t][0] for x in s)
                    return sum(G['cnt'][x][t][1] for x in s) / n if n else float('nan')
                v, lo, hi = boot(rec, S, n_boot, rng)
                row.update({f'recall_{t}': v, f'recall_{t}_lo': lo, f'recall_{t}_hi': hi,
                            f'n_{t}': sum(G['cnt'][x][t][0] for x in S)})
            row['idc_outside_range'] = sum(G['cnt'][x]['idc_outside_range'][0] for x in S)
            rows.append(row)
    return rows


# ------------------------------------------------------------------ detection-driven driving
def drive_scene(job):
    scen_dir, cfg, frs, idc_ids, bench = job
    sd = BenchScenario(scen_dir, cfg)
    P = Planner(cfg)
    H = int(round(cfg['horizon_s'] / cfg['dt']))
    cap = int(round(cfg['ttc_cap_s'] / cfg['dt']))
    K = max(H + cap, P.n + max(cfg['planner_ttc_steps']))
    ti_of = {ts: i for i, ts in enumerate(sd.timestamps)}
    m_acc = int(round(cfg['decision_window_s'] / cfg['dt']))
    out = []
    cache = {}
    for (mode, std), fr in frs:
        ts = fr['key'][1]
        if ts not in cache:
            scene = sd.build_frame(ti_of[ts], K=K)
            prep = P.prepare(scene)
            known = np.ones(len(scene['objects']['ids']), dtype=bool)   # oracle: every object present at t
            pl = P.plan(prep, known)
            cache[ts] = (scene, pl)
        scene, oracle = cache[ts]
        sc = det_scene(scene, fr, 0.5, cfg['score_thresh'], bsm=mode != 'ego_only')
        prep = P.prepare(sc)
        pl = P.plan(prep, np.ones(len(sc['objects']['ids']), dtype=bool))
        ev = P.evaluate_gt(prep, pl, gt_observation(scene), H)
        acc = (pl['v'][m_acc] - pl['v'][0]) / (m_acc * cfg['dt'])
        acc_o = (oracle['v'][m_acc] - oracle['v'][0]) / (m_acc * cfg['dt'])
        ids = idc_ids.get(ts, set())
        out.append({'mode': mode, 'std': std, 'scene': sd.name, 'ts': ts, 'at_fault': ev['at_fault'],
                    'has_idc': bool(ids),
                    'unsafe_idc': any(o in ev['at_fault_ids'] or ev['min_ttc'].get(o, np.inf) < cfg['ttc_threshold_s']
                                      for o in ids),
                    'hard_brake': acc < bench['hard_brake_mps2'], 'oracle_hard_brake': acc_o < bench['hard_brake_mps2'],
                    'decision': pl['decision'], 'oracle_decision': oracle['decision']})
    return out


def driving_rows(L, runs, data_dir, bench, rng, n_boot, workers):
    cfg = L['meta']['cfg']
    idc = defaultdict(lambda: defaultdict(set))
    for (scene, ts), fr in L['frames'].items():
        for r in fr['objects']:
            if r['idc']:
                idc[scene][ts].add(r['id'])
    by_scene = defaultdict(list)
    for (mode, std), run in runs.items():
        for fr in run['frames']:
            if tuple(fr['key']) in L['frames']:
                by_scene[fr['key'][0]].append(((mode, std), fr))
    jobs = [(os.path.join(data_dir, s), cfg, frs, dict(idc[s]), bench) for s, frs in by_scene.items()]
    res = []
    with Pool(workers) as pool:
        for part in pool.imap_unordered(drive_scene, jobs):
            res += part
    rows = []
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for r in res:
        g = (r['mode'], r['std']) + group_of(L, r['scene'])
        a = agg[g][r['scene']]
        a['n'] += 1
        a['af'] += r['at_fault']
        a['idc_frames'] += r['has_idc']
        a['unsafe_idc'] += r['unsafe_idc']
        a['false_alarm'] += r['hard_brake'] and not r['oracle_hard_brake']
        a['agree'] += r['decision'] == r['oracle_decision']
    for (mode, std, ty, kind), sc in sorted(agg.items()):
        S = sorted(sc)
        rate = lambda a, b: (lambda s: sum(sc[x][a] for x in s) / sum(sc[x][b] for x in s)
                             if sum(sc[x][b] for x in s) else float('nan'))
        row = {'model': mode, 'noise': std, 'type': ty, 'kind': kind, 'frames': int(sum(sc[x]['n'] for x in S))}
        for name, a, b in (('at_fault_rate', 'af', 'n'), ('idc_unsafe_rate', 'unsafe_idc', 'idc_frames'),
                           ('false_alarm_rate', 'false_alarm', 'n'), ('decision_agreement', 'agree', 'n')):
            v, lo, hi = boot(rate(a, b), S, n_boot, rng)
            row.update({name: v, name + '_lo': lo, name + '_hi': hi})
        rows.append(row)
    return rows, res


def write(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--dumps', default=None, help='run_bench.py out_dir (mode/noise_x/frames.pkl)')
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--exclude_invalid', default=None,
                    help='validate_scenes.py validation.csv: drop scenes that fail validation (sensitivity check)')
    args = ap.parse_args()
    with open(args.labels, 'rb') as f:
        L = pickle.load(f)
    if args.exclude_invalid:
        with open(args.exclude_invalid) as f:
            bad = {r['scene'] for r in csv.DictReader(f) if r['pass'] != 'True'}
        L['frames'] = {k: v for k, v in L['frames'].items() if k[0] not in bad}
        L['meta']['scenes'] = {k: v for k, v in L['meta']['scenes'].items() if k not in bad}
        print(f'excluded {len(bad)} scenes failing validation: {sorted(bad)}')
    bench = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench_config.yaml')))
    rng = np.random.default_rng(L['meta']['cfg']['seed'])
    os.makedirs(args.out_dir, exist_ok=True)
    ex = existence_rows(L, rng, args.n_boot)
    write(ex, os.path.join(args.out_dir, 'g1_existence.csv'))
    for r in ex:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    if args.dumps:
        runs = load_runs(args.dumps)
        det = detection_rows(L, runs, rng, args.n_boot, L['meta']['cfg']['score_thresh'])
        write(det, os.path.join(args.out_dir, 'g1_detection.csv'))
        for r in det:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith(('_lo', '_hi'))})
        drv, res = driving_rows(L, runs, args.data_dir, bench, rng, args.n_boot, args.workers)
        write(drv, os.path.join(args.out_dir, 'g1_driving.csv'))
        write(res, os.path.join(args.out_dir, 'g1_driving_frames.csv'))
        for r in drv:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith(('_lo', '_hi'))})


if __name__ == '__main__':
    main()
