# build impair.json for the v4 findings page from metrics_ext.csv (group 'all')
import csv, json, sys
src = sys.argv[1]; out = sys.argv[2]
rows = [r for r in csv.DictReader(open(src)) if r['group'] == 'all']
COND = [('clean', ''), ('latency 1', '_latency1'), ('latency 2', '_latency2'), ('pose noise', '@noise_0.2'),
        ('random peer dropped', '_target_rand0'), ('witness dropped', '_target0')]
MOD = [('CoAlign', 'fusion_noBA'), ('CoBEVT', 'heal_cobevt_fusion'), ('F-Cooper', 'heal_fcooper_fusion'),
       ('AttFuse', 'heal_attfuse_fusion'), ('DiscoNet', 'heal_disco_fusion')]
MET = [('rec_idc_iou0.7', 'Hidden-car recall, strict box (IoU 0.7)'),
       ('rec_idc_cd2.0', 'Hidden-car recall, centre within 2 m'),
       ('rec_idc_cdh2.0', 'Hidden-car recall, 2 m + heading within 30°')]
by = {}
for r in rows:
    by.setdefault(r['model'], {})[r['metric']] = r['value']
D = {'conds': [c for c, _ in COND], 'models': [m for m, _ in MOD], 'metrics': []}
for k, lab in MET:
    v = {}
    for m, base in MOD:
        for c, suf in COND:
            r = by.get(base + suf)
            if r and r.get(k) not in (None, ''):
                v.setdefault(m, {})[c] = float(r[k])
    D['metrics'].append({'label': lab, 'v': v})
D['note'] = ('176 pilot scenes. HEAL models run on the HPC A100s; CoAlign rows are the earlier laptop runs. '
             'Share of hidden-car (C1) frames where the model finds the car (1.00 = always).')
json.dump(D, open(out, 'w'), indent=1)
print(json.dumps(D)[:1500])
