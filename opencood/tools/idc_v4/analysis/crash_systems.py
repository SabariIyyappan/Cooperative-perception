"""Crash test over all pilot systems (5 fusion models x 6 V2X conditions, plus references): outcome rates and the
metric-outcome rank correlation. Outcome definitions: DECISIONS.md sections 7-8 (imported from openloop_summary.py).

The correlation is given pooled, without the dropped-peer conditions (they hide V from every model, so any recall
metric separates them), and within each condition (5 models, averaged). Ranks are tie-averaged. The CI resamples C1
scenes for the outcome only; the metric values are held fixed. This analysis is exploratory (pilot).

Usage: python crash_systems.py --out DIR
"""
import argparse, collections, csv, glob, os, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openloop_summary import avoidable_set, load, per_scene, stats

MODELS = [('CoAlign', 'fusion_noBA'), ('CoBEVT', 'heal_cobevt_fusion'), ('F-Cooper', 'heal_fcooper_fusion'),
          ('AttFuse', 'heal_attfuse_fusion'), ('DiscoNet', 'heal_disco_fusion')]
CONDS = [('clean', ''), ('latency1', '_latency1'), ('latency2', '_latency2'), ('noise0.2', '_noise0.2'),
         ('random_drop', '_target_rand0'), ('witness_drop', '_target0')]
REFS = ['oracle_full', 'oracle_full_trk', 'oracle_ego', 'ego_only', 'heal_attfuse_ego_only', 'heal_cobevt_ego_only']
METS = ['ap_iou0.5', 'ap_iou0.7', 'rec_idc_iou0.5', 'rec_idc_iou0.7', 'rec_idc_cd2.0', 'rec_idc_cdh2.0',
        'rec_idc_cdhs2.0']


def rho(x, y):
    a, b = rankdata(x), rankdata(y)
    return np.nan if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='../results/idc_v4')
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = a.results
    avoid = avoidable_set(load(R + '/openloop/pilot_track_pdm.csv'))
    M = {(r['model'].replace('@noise_', '_noise'), r['metric']): float(r['value'])
         for r in load(R + '/impair_hpc/metrics/metrics_ext.csv') if r['group'] == 'all'}
    names = {b + s: (m, c) for m, b in MODELS for c, s in CONDS}
    table, corr = [], []
    for var in ('track', 'heading'):
        by = collections.defaultdict(list)
        laptop = collections.defaultdict(list)
        for p in ('', '_trkoracle'):
            for r in load('%s/openloop/pilot_%s_pdm%s.csv' % (R, var, p)):
                laptop[r['system']].append(r)
        for p in sorted(glob.glob('%s/crash/out/*_%s_pdm.csv' % (R, var))):
            for r in load(p):
                by[r['system']].append(r)
        for s in ['fusion_noBA'] + REFS:
            if s in laptop:
                by[s] = laptop[s]
        missing = [s for s in names if s not in by or (s, METS[0]) not in M]
        assert not missing, missing
        rng, U = np.random.default_rng(0), {}
        for s, rows in by.items():
            assert s.startswith('oracle') or len(rows) == len(laptop['fusion_noBA']), (s, len(rows))
            ps = per_scene(rows, avoid)
            U[s] = {k: d['unsafe'] for k, d in ps.items() if d['cond'] == 'C1' and d['n_ev'] > 0}
            mo, co = names.get(s, (s, 'reference'))
            for k, (v, lo, hi, n) in stats(ps, a.reps, rng).items():
                table.append(dict(variant=var, model=mo, condition=co, outcome=k, value=v, lo=lo, hi=hi, n=n))
        if var == 'track':                                   # same model, HPC dumps vs laptop dumps
            for m, b in MODELS[1:]:
                l = {k: d['unsafe'] for k, d in per_scene(laptop[b], avoid).items() if d['cond'] == 'C1' and d['n_ev']}
                print('HPC vs laptop clean %-9s unsafe %.3f vs %.3f, scenes that differ: %d' % (
                    m, np.mean(list(U[b].values())), np.mean(list(l.values())), sum(U[b][k] != l[k] for k in l)))
        scenes = sorted(U['fusion_noBA'])
        S = list(names)
        Y = np.array([[U[s][k] for k in scenes] for s in S], float)
        X = {m: np.array([M[(s, m)] for s in S]) for m in METS}
        cnd = np.array([names[s][1] for s in S])
        nodrop = ~np.isin(cnd, ['random_drop', 'witness_drop'])
        sets = {'pooled': lambda x, y: rho(x, y), 'no_dropped_peer': lambda x, y: rho(x[nodrop], y[nodrop]),
                'within_condition': lambda x, y: np.nanmean([rho(x[cnd == c], y[cnd == c]) for c, _ in CONDS[:4]]),
                'clean_only': lambda x, y: rho(x[cnd == 'clean'], y[cnd == 'clean'])}
        idx = [rng.integers(0, len(scenes), len(scenes)) for _ in range(a.reps)]
        YB = [Y[:, i].mean(1) for i in idx]
        for nm, f in sets.items():
            B = {m: np.array([f(X[m], y) for y in YB]) for m in METS}
            for m in METS:
                lo, hi = np.nanpercentile(B[m], [2.5, 97.5])
                dlo, dhi = np.nanpercentile(B[m] - B['ap_iou0.7'], [2.5, 97.5])
                corr.append(dict(variant=var, systems=nm, metric=m, rho=f(X[m], Y.mean(1)), lo=lo, hi=hi,
                                 diff_vs_ap70_lo=dlo, diff_vs_ap70_hi=dhi))
    for fn, T in (('crash_outcomes.csv', table), ('crash_metric_corr.csv', corr)):
        with open(os.path.join(a.out, fn), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(T[0])); w.writeheader(); w.writerows(T)
    for var in ('track', 'heading'):
        for oc in ('c1_unsafe', 'c1_af_frame', 'c45_hard_brake'):
            V = {(t['model'], t['condition']): t for t in table if t['variant'] == var and t['outcome'] == oc}
            print('\n== %s %s  %s' % (var, oc, ' '.join('%12s' % c for c, _ in CONDS)))
            for m, _ in MODELS:
                print('%-22s' % m, ' '.join('%12.3f' % V[(m, c)]['value'] for c, _ in CONDS))
            print('refs', {s: round(V[(s, 'reference')]['value'], 3) for s in REFS if (s, 'reference') in V})
        for nm in ('pooled', 'no_dropped_peer', 'within_condition', 'clean_only'):
            print('\n-- rho with c1_unsafe, %s, %s' % (var, nm))
            for c in corr:
                if c['variant'] == var and c['systems'] == nm:
                    print('  %-17s %+.2f (%+.2f, %+.2f)  diff vs AP@0.7 (%+.2f, %+.2f)' % (
                        c['metric'], c['rho'], c['lo'], c['hi'], c['diff_vs_ap70_lo'], c['diff_vs_ap70_hi']))


if __name__ == '__main__':
    main()
