"""Per-frame timeline for the sample scenes: V's label (condition, ego LiDAR points, peers) and whether each model
detects V (IoU 0.5 and 2 m centre distance). Output: videos/timeline.json."""
import json, pickle, sys, os
sys.path.insert(0, '.')
from opencood.tools.idc_v3 import metrics_v3 as M
from opencood.tools.idc_v3.label_v3 import load_cfg
cfg = load_cfg()
SC = ['X1_m006_C1', 'X1_m006_C2', 'X1_m006_C3', 'X1_m006_C4', 'X1_m006_C5', 'X2_m001_C1', 'X3_m001_C1', 'T1_m001_C1',
      'T2_m001_C1', 'M1_m001_C1', 'L1_m001_C1', 'L2_m001_C1', 'R1_m001_C1', 'P1_m001_C1']
MODELS = {'CoAlign': 'fusion_noBA', 'CoBEVT': 'heal_cobevt_fusion', 'F-Cooper': 'heal_fcooper_fusion',
          'AttFuse': 'heal_attfuse_fusion', 'Ego only': 'ego_only'}
P = '../results/idc_v3/P3/'
labels = pickle.load(open(P + 'labels_v3_suite.pkl', 'rb'))
out = {}
for s in SC:
    keys = sorted(k for k in labels['frames'] if k[0] == s)
    rows = []
    for k in keys:
        fr = labels['frames'][k]
        v = [r for r in fr['objects'] if r['role'] == 'conflict']
        v = v[0] if v else None
        rows.append({'count': int(k[1]), 'cond': v['cond'] if v else 'none', 'ego_pts': int(v['ego_pts']) if v else 0,
                     'n_peers': int(v['n_peers']) if v else 0, 'idc': bool(v['idc']) if v else False,
                     'vid': v['id'] if v else None})
    meta = labels['meta']['scenes'][s]
    out[s] = {'meta': {k: meta.get(k) for k in ('template', 'family', 'target_condition', 'town', 'occluder_kind',
                                                   'connected_occluder', 'n_peers')}, 'frames': rows, 'det': {}}
for mname, d in MODELS.items():
    run = pickle.load(open(P + 'dumps/%s/noise_0/frames.pkl' % d, 'rb'))
    sub = {'frames': [f for f in run['frames'] if tuple(f['key'])[0] in out]}
    tables, _ = M.build_tables(sub, labels, ['iou0.5', 'cd2.0'], cfg['centre_dist_m'])
    for s, tb in tables.items():
        ts = [int(t) for t, _ in tb.frames]
        vid = {r['count']: r['vid'] for r in out[s]['frames']}
        res = {}
        for c in ('iou0.5', 'cd2.0'):
            res[c] = [bool(vid.get(t) is not None and tb.det[c].get((fi, vid.get(t)), -1.0) >= cfg['score_thresh'])
                      for fi, t in enumerate(ts)]
        out[s]['det'][mname] = {'counts': ts, **res}
    print(mname, 'done', flush=True)
json.dump(out, open('../results/idc_v3/videos/timeline.json', 'w'))
for s in SC:
    f = out[s]['frames']; c1 = sum(r['cond'] == 'C1' for r in f)
    print(s, 'C1 frames', c1, {m: sum(v['iou0.5']) for m, v in out[s]['det'].items()})
