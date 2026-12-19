"""Does a wrong heading alone cause crashes? Turned minus unturned oracle (DECISIONS.md section 12).
Usage (from CoAlign/): python opencood/tools/idc_v4/analysis/turned_oracle.py RUN_DIR   (track.csv, heading.csv)"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openloop_summary import avoidable_set, load, per_scene
R = '../results'
run = sys.argv[1]
avoid = avoidable_set(load(R + '/idc_v4/openloop/pilot_track_pdm.csv'))
L = pickle.load(open(R + '/idc_v3/P3/labels_v3_suite.pkl', 'rb'))['frames']
F = pickle.load(open(R + '/idc_v3/P3/dumps/heal_fcooper_fusion/noise_0/frames.pkl', 'rb'))['frames']
ang = {}
for fr in F:
    lab = L.get(tuple(fr['key'])); cav = [int(c) for c in fr['cav_id_list']]
    for o in (lab['objects'] if lab else []):
        if o['idc'] and len(o['peers']) == 1 and int(o['peers'][0]) in cav:
            d = fr['lidar_pose_clean'][cav.index(int(o['peers'][0]))][4] - fr['lidar_pose_clean'][0][4]
            ang.setdefault(fr['key'][0], []).append(abs((d + 180) % 360 - 180))
rng = np.random.default_rng(303)
for var in ('track', 'heading'):
    rows = load('%s/%s.csv' % (run, var))
    D = {s: per_scene([r for r in rows if r['system'] == s], avoid) for s in sorted({r['system'] for r in rows})}
    sc = sorted(s for s, d in D['oracle_full_trk'].items() if d['n_ev'] > 0)
    A = {k: np.array([[d[s]['af'], d[s]['n_ev'], d[s]['unsafe'], d[s]['ttc']] for s in sc], float) for k, d in D.items()}
    I = [np.arange(len(sc))] + [rng.integers(0, len(sc), len(sc)) for _ in range(5000)]
    f = {'unsafe': lambda a: a[:, 2].mean(), 'af_frame': lambda a: a[:, 0].sum() / a[:, 1].sum(),
         'ttc_frame': lambda a: a[:, 3].sum() / a[:, 1].sum()}
    print('\n== %s, %d scenes, %d event frames' % (var, len(sc), A['oracle_full_trk'][:, 1].sum()))
    for k in A:
        for n, g in f.items():
            d = np.array([g(A[k][i]) - g(A['oracle_full_trk'][i]) for i in I])
            print('%-24s %-9s %.3f  minus unturned %+.3f (%+.3f, %+.3f)' % (k, n, g(A[k]), d[0], *np.percentile(d[1:], [2.5, 97.5])))
    m = np.array([np.median(ang.get(s, [np.nan])) for s in sc])
    for lo, hi in ((0, 20), (20, 70), (70, 110), (110, 181)):
        q = (m >= lo) & (m < hi)
        print('peer angle %3d-%3d: n=%2d' % (lo, min(hi, 180), q.sum()), ' '.join(
            '%s unsafe %d af %.3f |' % (k[12:], A[k][q, 2].sum(), A[k][q, 0].sum() / max(1, A[k][q, 1].sum())) for k in A))
