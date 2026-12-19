"""H2 on the pilot: does predicting along the box heading hurt the wrong-heading models more than the right-heading ones?
Effect = outcome(heading variant) - outcome(track variant), per model, clean HPC/laptop dumps; paired scene bootstrap
of the group difference (F-Cooper, AttFuse, DiscoNet) - (CoAlign, CoBEVT). Outcomes: DECISIONS.md section 7.
Also the bootstrap difference in rank correlation between cdh2.0 and cd2.0. Usage: python heading_effect.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crash_systems import CONDS, MODELS, rho
from openloop_summary import avoidable_set, load, per_scene
R = '../results/idc_v4'
avoid = avoidable_set(load(R + '/openloop/pilot_track_pdm.csv'))

def get(dump, var):
    p = '%s/crash/out/%s_%s_pdm.csv' % (R, dump, var)
    rows = load(p) if os.path.isfile(p) else [r for r in load('%s/openloop/pilot_%s_pdm.csv' % (R, var)) if r['system'] == dump]
    return {k: d for k, d in per_scene(rows, avoid).items() if d['cond'] == 'C1' and d['n_ev'] > 0}

D = {(m, c, v): get(b + s, v) for m, b in MODELS for c, s in CONDS for v in ('track', 'heading')}
sc = sorted(D[('CoAlign', 'clean', 'track')]); n = len(sc)
A = {k: np.array([[d[s]['af'], d[s]['n_ev'], d[s]['unsafe']] for s in sc], float) for k, d in D.items()}
rng = np.random.default_rng(0); I = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(5000)]
fr = lambda k, i: A[k][i, 0].sum() / A[k][i, 1].sum()
un = lambda k, i: A[k][i, 2].mean()
for nm, f in (('af_frame', fr), ('unsafe', un)):
    for c in ('clean', 'latency1', 'latency2', 'noise0.2'):
        e = {m: np.array([f((m, c, 'heading'), i) - f((m, c, 'track'), i) for i in I]) for m, _ in MODELS}
        g = np.mean([e[m] for m in ('F-Cooper', 'AttFuse', 'DiscoNet')], 0) - np.mean([e[m] for m in ('CoAlign', 'CoBEVT')], 0)
        print('%-9s %-9s' % (nm, c), ' '.join('%s %+.3f' % (m, e[m][0]) for m in e),
              '| wrong-right %+.3f (%+.3f, %+.3f)' % (g[0], *np.percentile(g[1:], [2.5, 97.5])))
M = {(r['model'].replace('@noise_', '_noise'), r['metric']): float(r['value'])
     for r in load(R + '/impair_hpc/metrics/metrics_ext.csv') if r['group'] == 'all'}
for nm, cs in (('pooled', CONDS), ('no_dropped_peer', CONDS[:4])):
    S = [(m, c, b + s) for m, b in MODELS for c, s in cs]
    Y = np.array([[un((m, c, 'track'), i) for m, c, _ in S] for i in I])
    x = {k: [M[(d, k)] for *_, d in S] for k in ('rec_idc_cdh2.0', 'rec_idc_cd2.0')}
    d = np.array([rho(x['rec_idc_cdh2.0'], y) - rho(x['rec_idc_cd2.0'], y) for y in Y])
    print('rho(cdh)-rho(cd), track,', nm, '%+.2f (%+.2f, %+.2f)' % (d[0], *np.percentile(d[1:], [2.5, 97.5])))
