"""Compare a regenerated scene with the laptop original: frames, actors, role trajectories, LiDAR point counts."""
import os, sys, yaml, numpy as np
a, b = sys.argv[1], sys.argv[2]
def ld(d):
    m = yaml.safe_load(open(os.path.join(d, 'scenario_meta.yaml')))
    g = yaml.safe_load(open(os.path.join(d, 'gt_actors.yaml')))
    return m, g
ma, ga = ld(a); mb, gb = ld(b)
ts = sorted(set(ga) & set(gb))
print('frames', len(ga), len(gb), 'common', len(ts))
print('actors per frame (first)', len(ga[ts[0]]), len(gb[ts[0]]))
ra = ma.get('roles', {}); rb = mb.get('roles', {})
def flat(r):
    out = {}
    for k, v in (r or {}).items():
        if isinstance(v, int): out[k] = v
        elif isinstance(v, list):
            for j, x in enumerate(v):
                out[f'{k}{j}'] = x['id'] if isinstance(x, dict) else x
    return out
ia, ib = flat(ra), flat(rb)
for role in sorted(set(ia) & set(ib)):
    d = [np.hypot(*(np.array(ga[t][ia[role]]['location'][:2]) - np.array(gb[t][ib[role]]['location'][:2])))
         for t in ts if ia[role] in ga[t] and ib[role] in gb[t]]
    print(f'{role:14s} max pos diff {max(d):.3f} m over {len(d)} frames' if d else role + ' none')
ca, cb = [str(c) for c in ma['cav_ids']], [str(c) for c in mb['cav_ids']]
for x, y in zip(ca, cb):
    fa = sorted(f for f in os.listdir(os.path.join(a, x)) if f.endswith('.pcd'))[:5]
    na = [os.path.getsize(os.path.join(a, x, f)) for f in fa]
    nb = [os.path.getsize(os.path.join(b, y, f)) if os.path.exists(os.path.join(b, y, f)) else -1 for f in fa]
    print('cav', x, y, 'pcd bytes a', na, 'b', nb)
