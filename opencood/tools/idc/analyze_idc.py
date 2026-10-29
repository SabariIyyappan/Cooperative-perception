# -*- coding: utf-8 -*-
"""
IDC stage 10: Phase 1 tables (E1-E5) from label_idc.py outputs.

E1  counts per class, plan-changing / safety-critical / IDC / redundant-critical,
    IDC events (runs of consecutive frames of one object), planner sanity
    (GT at-fault rate of full-scene vs ego-only plans, decision mix), per label
    variant given with --variants.
E2  heuristics vs IDC among sole_source candidates: AUROC (scenario-bootstrap CI),
    precision at k = #IDC, #IDC outside the top k.
E3  concentration of the positive CNS over shared objects (sole + multi) and,
    as a null, over ego_visible objects: share held by the top 1/5/10 %, by IDC;
    Lorenz curve points; value of cooperation per frame.
E4  Shapley mass per peer by peer-ego distance band; IDC per frame vs #agents.
E5  Jaccard of IDC instance sets: primary vs TTC thresholds (recomputed from the
    stored TTCs) and vs every --variants label file.

Usage:
  python opencood/tools/idc/analyze_idc.py --labels ../results/idc/phase1/labels_test.pkl \
      --data_dir dataset/OPV2V/test --out_dir ../results/idc/phase1 \
      --variants tau1=../results/idc/phase1/labels_test_tau1.pkl ...
"""

import argparse
import csv
import json
import math
import os
import pickle
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from opencood.tools.idc.heuristics import HEURISTICS
from opencood.tools.idc.scene_builder import ScenarioData
from opencood.tools.visrecall.analyze_visrecall import bootstrap

E1_COUNTS = ('frames', 'failed_frames', 'objects', 'ego_visible', 'unavailable', 'sole_source', 'multi_source',
             'sole_source_noncav', 'multi_source_noncav', 'sole_plan_changing', 'sole_safety_critical', 'idc',
             'idc_events', 'redundant_critical', 'redundant_events', 'coop_irrelevant',
             'egovis_safety_critical')


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def candidates(fr, r, cfg):
    return not fr['failed'] and (not r['is_cav'] or not cfg['cav_states_known'])


def events(instances):
    """instances: set of (scenario, timestamp, id) -> number of runs of consecutive frames."""
    by = defaultdict(list)
    for s, ts, i in instances:
        by[(s, i)].append(int(ts))
    n = 0
    for v in by.values():
        v = sorted(v)
        n += 1 + sum(1 for a, b in zip(v, v[1:]) if b - a > 2)
    return n


def idc_set(frames, thr=None, cfg=None, key='idc'):
    out = set()
    for k, fr in frames.items():
        for r in fr['objects']:
            if thr is None:
                hit = r[key]
            else:
                ok_cls = r['cls'] == ('sole_source' if key == 'idc' else 'multi_source')
                bad_wo = r['coll_wo'] or r['ttc_wo'] < thr
                bad_full = r['coll_full'] or r['ttc_full'] < thr
                hit = ok_cls and r['removed'] and bad_wo and not bad_full and candidates(fr, r, cfg)
            if hit:
                out.add((k[0], k[1], r['id']))
    return out


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else float('nan')


# ------------------------------------------------------------------ E1
def e1(frames, cfg):
    per = defaultdict(lambda: defaultdict(int))
    sanity = defaultdict(lambda: defaultdict(float))
    idc_inst, red_inst = set(), set()
    for (s, ts), fr in frames.items():
        c = per[s]
        c['frames'] += 1
        c['failed_frames'] += int(fr['failed'])
        z = sanity[s]
        z['n'] += 1
        z['full_af'] += int(fr['full']['at_fault'])
        z['ego_af'] += int(fr['ego_only']['at_fault'])
        z['full_brake'] += int(fr['full']['decision'] == 'brake')
        z['full_slow'] += int(fr['full']['decision'] == 'slow')
        z['emergency'] += int(fr['full']['emergency'])
        z['stop_line'] += int(fr['stop_line'])
        z['beyond_path'] += int(fr['full']['beyond_logged_path'])
        z['value_pos'] += int(fr['value_coop'] > 1e-9)
        for r in fr['objects']:
            if r['is_cav'] and cfg.get('exclude_agent_bodies', False):
                continue                    # connected cars' bodies are not labelled objects
            c['objects'] += 1
            c[r['cls']] += 1
            if not r['is_cav'] and r['cls'] in ('sole_source', 'multi_source'):
                c[r['cls'] + '_noncav'] += 1
            if r['cls'] == 'sole_source' and candidates(fr, r, cfg):
                c['sole_plan_changing'] += int(r['plan_changing'])
                c['sole_safety_critical'] += int(r['safety_critical'])
            if r['cls'] == 'ego_visible' and not fr['failed']:
                c['egovis_safety_critical'] += int(r['safety_critical'])
            c['idc'] += int(r['idc'])
            c['redundant_critical'] += int(r['redundant_critical'])
            c['coop_irrelevant'] += int(r['coop_irrelevant'])
            if r['idc']:
                idc_inst.add((s, ts, r['id']))
            if r['redundant_critical']:
                red_inst.add((s, ts, r['id']))
    for s in per:
        per[s]['idc_events'] = events({x for x in idc_inst if x[0] == s})
        per[s]['redundant_events'] = events({x for x in red_inst if x[0] == s})
    return per, sanity


def write_e1(variant_results, out_dir, rng, n_boot):
    rows, srows = [], []
    for name, (per, sanity) in variant_results.items():
        scens = sorted(per)
        tot = {k: sum(per[s][k] for s in scens) for k in E1_COUNTS}
        rows.append([name, 'ALL'] + [tot[k] for k in E1_COUNTS])
        for s in scens:
            rows.append([name, s] + [per[s][k] for k in E1_COUNTS])

        def rate(sc, k):
            n = sum(sanity[s]['n'] for s in sc)
            return sum(sanity[s][k] for s in sc) / n if n else float('nan')
        for k in ('full_af', 'ego_af', 'full_brake', 'full_slow', 'emergency', 'stop_line', 'beyond_path',
                  'value_pos'):
            lo, hi = bootstrap(lambda sc, k=k: rate(sc, k), scens, n_boot, rng)
            srows.append([name, k, rate(scens, k), lo, hi])
        d = lambda sc: rate(sc, 'ego_af') - rate(sc, 'full_af')
        lo, hi = bootstrap(d, scens, n_boot, rng)
        srows.append([name, 'ego_af-full_af', d(scens), lo, hi])
    with open(os.path.join(out_dir, 'e1_counts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['variant', 'scenario'] + list(E1_COUNTS))
        w.writerows(rows)
    with open(os.path.join(out_dir, 'e1_planner_sanity.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['variant', 'metric', 'value', 'ci_lo', 'ci_hi'])
        w.writerows(srows)
    return rows, srows


# ------------------------------------------------------------------ E2
def e2(frames, cfg, out_dir, rng, n_boot):
    data = defaultdict(list)       # scenario -> list of (label, {h: score})
    for (s, ts), fr in frames.items():
        for r in fr['objects']:
            if r['cls'] == 'sole_source' and candidates(fr, r, cfg):
                data[s].append((int(r['idc']), {h: r['h_' + h] for h in HEURISTICS}))
    scens = sorted(data)
    rows = []
    for h in HEURISTICS:
        def auc(sc, h=h):
            y = [l for s in sc for l, _ in data[s]]
            x = [v[h] for s in sc for _, v in data[s]]
            if len(set(y)) < 2:
                return float('nan')
            return roc_auc_score(y, x)
        y = np.array([l for s in scens for l, _ in data[s]])
        x = np.array([v[h] for s in scens for _, v in data[s]])
        k = int(y.sum())
        a = auc(scens)
        lo, hi = bootstrap(auc, scens, n_boot, rng)
        if k:
            top = np.argsort(-x, kind='stable')[:k]
            p_at_k = y[top].mean()
            outside = k - int(y[top].sum())
        else:
            p_at_k, outside = float('nan'), 0
        rows.append([h, len(y), k, a, lo, hi, p_at_k, outside])
    with open(os.path.join(out_dir, 'e2_heuristics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['heuristic', 'n_sole_source', 'n_idc', 'auroc', 'ci_lo', 'ci_hi', 'precision_at_k',
                    'idc_outside_top_k'])
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------ E3
def concentration(values):
    v = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0, None))[::-1]
    tot = v.sum()
    if tot <= 0 or len(v) == 0:
        return {q: float('nan') for q in (0.01, 0.05, 0.10)}, np.zeros(0), np.zeros(0)
    cum = np.cumsum(v) / tot
    frac = np.arange(1, len(v) + 1) / len(v)
    share = {q: float(cum[max(int(math.ceil(q * len(v))) - 1, 0)]) for q in (0.01, 0.05, 0.10)}
    return share, frac, cum


def e3(frames, cfg, out_dir):
    shared, egov, idc_cns, sc_cns = [], [], 0.0, 0.0
    for fr in frames.values():
        if fr['failed']:
            continue
        for r in fr['objects']:
            if not r['removed'] or not candidates(fr, r, cfg):
                continue
            if r['cls'] in ('sole_source', 'multi_source'):
                shared.append(r['cns'])
                if r['idc']:
                    idc_cns += max(r['cns'], 0)
                if r['safety_critical']:
                    sc_cns += max(r['cns'], 0)
            elif r['cls'] == 'ego_visible':
                egov.append(r['cns'])
    rows, curves = [], {}
    for name, vals in (('shared', shared), ('ego_visible', egov)):
        share, frac, cum = concentration(vals)
        pos = np.clip(vals, 0, None).sum() if vals else 0.0
        rows.append([name, len(vals), int((np.asarray(vals) > 1e-9).sum()) if vals else 0, pos,
                     share[0.01], share[0.05], share[0.10]])
        curves[name] = (frac, cum)
    tot_shared = np.clip(shared, 0, None).sum() if shared else 0.0
    vc = [fr['value_coop'] for fr in frames.values() if not fr['failed']]
    with open(os.path.join(out_dir, 'e3_concentration.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'n_objects', 'n_positive_cns', 'sum_positive_cns', 'top1pct_share', 'top5pct_share',
                    'top10pct_share'])
        w.writerows(rows)
        w.writerow([])
        w.writerow(['idc_share_of_shared_positive_cns', idc_cns / tot_shared if tot_shared else float('nan')])
        w.writerow(['safety_critical_share_of_shared_positive_cns',
                    sc_cns / tot_shared if tot_shared else float('nan')])
        w.writerow(['frames', len(vc), 'frames_value_coop_pos', int(np.sum(np.asarray(vc) > 1e-9)),
                    'sum_value_coop', float(np.sum(vc))])
    with open(os.path.join(out_dir, 'e3_lorenz.pkl'), 'wb') as f:
        pickle.dump(curves, f)
    return rows


# ------------------------------------------------------------------ E4
def e4(frames, data_dir, cfg, out_dir):
    peer_dist = {}
    if data_dir:
        for s in sorted({k[0] for k in frames}):
            sd = ScenarioData(os.path.join(data_dir, s), cfg)
            for ti, ts in enumerate(sd.timestamps):
                e = sd.lidar_pose[sd.cav_ids[0]][ti]
                for c in sd.cav_ids[1:]:
                    p = sd.lidar_pose[c][ti]
                    peer_dist[(s, ts, c)] = math.hypot(p[0] - e[0], p[1] - e[1])
    bands = [(0, 20), (20, 40), (40, 70)]
    mass = defaultdict(lambda: [0, 0.0, 0.0])
    by_agents = defaultdict(lambda: [0, 0, 0])
    for (s, ts), fr in frames.items():
        n_idc = sum(r['idc'] for r in fr['objects'])
        a = by_agents[len(fr['agents'])]
        a[0] += 1
        a[1] += n_idc
        a[2] += int(n_idc > 0)
        if fr['failed']:
            continue
        for c, phi in fr['shapley'].items():
            d = peer_dist.get((s, ts, c), float('nan'))
            b = next((f'{lo}-{hi}m' for lo, hi in bands if lo <= d < hi), 'unknown')
            m = mass[b]
            m[0] += 1
            m[1] += phi
            m[2] += abs(phi)
    with open(os.path.join(out_dir, 'e4_attribution.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['peer_distance_band', 'n_peer_frames', 'sum_shapley', 'sum_abs_shapley', 'mean_shapley'])
        for b, (n, s1, s2) in sorted(mass.items()):
            w.writerow([b, n, s1, s2, s1 / n if n else float('nan')])
        w.writerow([])
        w.writerow(['n_agents', 'frames', 'idc_instances', 'frames_with_idc', 'idc_per_frame'])
        for k, (n, i, fi) in sorted(by_agents.items()):
            w.writerow([k, n, i, fi, i / n if n else float('nan')])


def failure_audit(frames, data_dir, cfg, out_dir):
    """
    Failed frames (full-scene plan at fault on GT): does the logged ego itself overlap the
    same object within the horizon (raw boxes / inflated as in the GT check)? Such frames are
    dataset or evaluation artefacts rather than planner errors.
    """
    from opencood.tools.idc.geometry import obb_overlap
    H = int(round(cfg['horizon_s'] / cfg['dt']))
    rows = []
    sds = {}
    for (s, ts), fr in sorted(frames.items()):
        if not fr['failed']:
            continue
        if s not in sds:
            sds[s] = ScenarioData(os.path.join(data_dir, s), cfg)
        sd = sds[s]
        ti = sd.timestamps.index(ts)
        ei = sd.id_index[int(sd.cav_ids[0])]
        hi = min(ti + H, len(sd.timestamps) - 1)
        eg = sd.box[ei, ti:hi + 1]
        raw = infl = False
        for oid in fr['full']['at_fault_ids']:
            i = sd.id_index[oid]
            ok = sd.valid[i, ti:hi + 1]
            ob = sd.box[i, ti:hi + 1]
            obi = ob.copy()
            obi[:, 3:] += cfg['box_inflation_m']
            raw |= bool((obb_overlap(eg, ob) & ok).any())
            infl |= bool((obb_overlap(eg, obi) & ok).any())
        rows.append([s, ts, '|'.join(map(str, fr['full']['at_fault_ids'])), fr['ego_only']['at_fault'],
                     raw, infl])
    with open(os.path.join(out_dir, 'e1_failures.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'timestamp', 'at_fault_ids', 'ego_only_at_fault', 'logged_ego_overlaps_raw',
                    'logged_ego_overlaps_inflated'])
        w.writerows(rows)
    n = len(frames)
    n_art = sum(1 for r in rows if r[5])
    return {'failed': len(rows), 'logged_ego_also_fails': n_art,
            'failure_rate': len(rows) / n if n else float('nan'),
            'failure_rate_excl_logged_conflict': (len(rows) - n_art) / max(n - n_art, 1)}


# ------------------------------------------------------------------ E5
def e5(frames, cfg, variants, out_dir):
    base = idc_set(frames)
    rows = [['primary', len(base), events(base), 1.0, len(base)]]
    for thr in (1.0, 2.0):
        v = idc_set(frames, thr=thr, cfg=cfg)
        rows.append([f'ttc{thr}', len(v), events(v), jaccard(base, v), len(base & v)])
    for name, L in variants.items():
        v = idc_set(L['frames'])
        common = set(L['frames']) & set(frames)
        b = {x for x in base if (x[0], x[1]) in common}
        v = {x for x in v if (x[0], x[1]) in common}
        rows.append([name, len(v), events(v), jaccard(b, v), len(b & v)])
    with open(os.path.join(out_dir, 'e5_stability.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['variant', 'n_idc', 'idc_events', 'jaccard_vs_primary', 'intersection'])
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--data_dir', default=None, help='for E4 peer distances')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--variants', nargs='*', default=[], help='name=path to label pickles')
    ap.add_argument('--n_boot', type=int, default=None)
    args = ap.parse_args()

    L = load(args.labels)
    cfg, frames = L['meta']['cfg'], L['frames']
    n_boot = args.n_boot or cfg['bootstrap_reps']
    rng = np.random.default_rng(cfg['seed'])
    variants = {}
    for kv in args.variants:
        k, p = kv.split('=', 1)
        if os.path.isfile(p):
            variants[k] = load(p)
        else:
            print(f'WARNING missing variant {k}: {p}')
    os.makedirs(args.out_dir, exist_ok=True)

    res = {'primary': e1(frames, cfg)}
    for k, V in variants.items():
        res[k] = e1(V['frames'], V['meta']['cfg'])
    rows, srows = write_e1(res, args.out_dir, rng, n_boot)
    e2r = e2(frames, cfg, args.out_dir, rng, n_boot)
    e3r = e3(frames, cfg, args.out_dir)
    e4(frames, args.data_dir, cfg, args.out_dir)
    e5r = e5(frames, cfg, variants, args.out_dir)
    fa = failure_audit(frames, args.data_dir, cfg, args.out_dir) if args.data_dir else {}

    hdr = list(E1_COUNTS)
    print('E1 totals:')
    for r in rows:
        if r[1] == 'ALL':
            print('  ', r[0], json.dumps(dict(zip(hdr, r[2:]))))
    print('E1 planner sanity:')
    for r in srows:
        print('  ', r)
    print('E2:', *e2r, sep='\n   ')
    print('E3:', *e3r, sep='\n   ')
    print('E5:', *e5r, sep='\n   ')
    print('failure audit:', fa)


if __name__ == '__main__':
    main()
