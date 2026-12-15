"""Open-loop outcome summary per DECISIONS.md section 7, plus metric-outcome rank correlation (gate GB, pilot).

Usage: python openloop_summary.py --runs track.csv [heading.csv] --oracle track.csv --metrics metrics_ext.csv --out DIR
"""
import argparse, collections, csv, itertools, os
import numpy as np

def load(p):
    return list(csv.DictReader(open(p)))

def avoidable_set(oracle_rows):
    """(scene, ts) frames where oracle_full is not at fault with the conflict car."""
    return {(r['scene'], r['ts']) for r in oracle_rows
            if r['system'] == 'oracle_full' and r['af_conflict'] == '0'}

def per_scene(rows, avoid):
    """scene -> dict of per-scene outcome values for one system."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r['scene']].append(r)
    out = {}
    for s, rs in by.items():
        cond = rs[0]['cond']
        ev = [r for r in rs if r['conflict_idc'] == '1' and (s, r['ts']) in avoid]
        d = {'cond': cond, 'n_ev': len(ev),
             'af': sum(r['af_conflict'] == '1' for r in ev),
             'ttc': sum(r['ttc_conflict_lt'] == '1' for r in ev),
             'hb': sum(r['decision'] == 'brake' and r['oracle_decision'] != 'brake' for r in rs), 'n_all': len(rs)}
        d['unsafe'] = int(d['af'] > 0) if d['n_ev'] else None
        out[s] = d
    return out

def stats(ps, reps, rng):
    """Point + scene-bootstrap 95% CI for each outcome."""
    c1 = [d for d in ps.values() if d['cond'] == 'C1' and d['n_ev'] > 0]
    c45 = [d for d in ps.values() if d['cond'] in ('C4', 'C5')]
    def f_unsafe(x): return np.mean([d['unsafe'] for d in x]) if x else np.nan
    def f_af(x): return sum(d['af'] for d in x) / max(1, sum(d['n_ev'] for d in x))
    def f_ttc(x): return sum(d['ttc'] for d in x) / max(1, sum(d['n_ev'] for d in x))
    def f_hb(x): return sum(d['hb'] for d in x) / max(1, sum(d['n_all'] for d in x))
    res = {}
    for name, f, pool in [('c1_unsafe', f_unsafe, c1), ('c1_af_frame', f_af, c1),
                          ('c1_ttc_frame', f_ttc, c1), ('c45_hard_brake', f_hb, c45)]:
        v = f(pool)
        bs = [f([pool[i] for i in rng.integers(0, len(pool), len(pool))]) for _ in range(reps)] if pool else []
        lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
        res[name] = (v, lo, hi, len(pool))
    return res

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def kendall(a, b):
    s = 0; n = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        x = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]); s += x; n += 1
    return s / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--oracle', required=True)
    ap.add_argument('--metrics', required=True)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    avoid = avoidable_set(load(a.oracle))
    rng = np.random.default_rng(0)
    table = []
    for p in a.runs:
        rows = load(p)
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r['system'], r['variant'], r['planner'])].append(r)
        for (sysn, var, pl), rs in sorted(groups.items()):
            st = stats(per_scene(rs, avoid), a.reps, rng)
            for k, (v, lo, hi, n) in st.items():
                table.append(dict(system=sysn, variant=var, planner=pl, outcome=k,
                                  value=v, lo=lo, hi=hi, n=n))
    with open(os.path.join(a.out, 'openloop_outcomes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)

    # metric-outcome rank correlation across the fusion models (track variant, primary planner)
    M = {(r['model'], r['metric']): float(r['value']) for r in load(a.metrics) if r['group'] == 'all'}
    mets = ['rec_idc_iou0.7', 'rec_idc_iou0.5', 'rec_idc_cd2.0', 'rec_idc_cdh2.0', 'rec_idc_cdhs2.0',
            'idcap_iou0.7', 'idcap_cd2.0', 'idcap_cdh2.0', 'herr_fold_idc_gt30', 'fp_path']
    lines = []
    for var in sorted({t['variant'] for t in table}):
        for pl in sorted({t['planner'] for t in table}):
            for oc in ['c1_unsafe', 'c1_af_frame', 'c45_hard_brake']:
                O = {t['system']: t['value'] for t in table
                     if t['variant'] == var and t['planner'] == pl and t['outcome'] == oc}
                sysl = [s for s in O if all((s, m) in M for m in mets) and not np.isnan(O[s])]
                if len(sysl) < 4:
                    continue
                for m in mets:
                    x = [M[(s, m)] for s in sysl]; y = [O[s] for s in sysl]
                    lines.append(dict(variant=var, planner=pl, outcome=oc, metric=m, n_sys=len(sysl),
                                      spearman=spearman(x, y), kendall=kendall(x, y)))
    if lines:
        with open(os.path.join(a.out, 'metric_outcome_corr.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
    for t in table:
        if t['outcome'] in ('c1_unsafe', 'c45_hard_brake'):
            print(f"{t['variant']:8s} {t['planner']:4s} {t['system']:24s} {t['outcome']:15s} "
                  f"{t['value']:.3f} ({t['lo']:.3f}-{t['hi']:.3f}) n={t['n']}")
    for l in lines:
        if l['outcome'] == 'c1_unsafe':
            print(f"corr {l['variant']} {l['planner']} {l['metric']:20s} rho={l['spearman']:+.2f} tau={l['kendall']:+.2f} n={l['n_sys']}")

if __name__ == '__main__':
    main()
