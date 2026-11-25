import pickle, numpy as np
R='/home/wencen/cav_research/results/'
V=pickle.load(open(R+'visrecall/visibility_opv2v_test.pkl','rb'))['frames']
def yaw(c):
    b=c[:4,:2]; e1=b[1]-b[0]; e2=b[2]-b[1]
    v=e1 if np.linalg.norm(e1)>=np.linalg.norm(e2) else e2
    return np.degrees(np.arctan2(v[1],v[0]))%180
def d180(a,b):
    d=abs(a-b)%180; return min(d,180-d)
runs={'CoAlign':R+'visrecall/fusion_noBA/noise_0/frames.pkl'}
for m in ('fcooper','attfuse','disco','cobevt'):
    runs[m]=R+f'idc_bench/E5/native/opv2v/dumps/heal_{m}_fusion/noise_0/frames.pkl'
for name,p in runs.items():
    F=pickle.load(open(p,'rb'))['frames']
    out={'peer':{},'ego':{}}
    nmiss=0
    for fr in F:
        v=V.get(tuple(fr['key']))
        if v is None: nmiss+=1; continue
        cav=[str(c) for c in fr['cav_id_list']]; ego=cav[0]; pose=fr['lidar_pose']
        keep=fr['pred_score']>=0.2; pc=fr['pred_corners'][keep]
        if len(pc)==0: continue
        pctr=pc[:,:4,:2].mean(1)
        for gid,gc in zip(fr['gt_ids'],fr['gt_corners']):
            o=v['objects'].get(int(gid))
            if o is None or o['is_cav']: continue
            vis=o['vis']; ep=vis.get(ego,(0,))[0]
            gyaw=yaw(gc); orient='perp' if d180(gyaw,0)>45 else 'par'
            d=np.linalg.norm(pctr-gc[:4,:2].mean(0),axis=1); k=int(np.argmin(d))
            if d[k]>2: continue
            err=d180(yaw(pc[k]),gyaw)
            if ep>=3:
                out['ego'].setdefault(orient,[]).append(err); continue
            seers=[c for c in cav[1:] if vis.get(c,(0,))[0]>=3]
            if len(seers)!=1: continue
            j=cav.index(seers[0]); rel=d180(pose[j][4],pose[0][4])
            b='0-20' if rel<20 else ('20-70' if rel<70 else '70-90')
            out['peer'].setdefault(b,[]).append(err)
    print(f'\n=== {name} on OPV2V test (frames not in vis labels: {nmiss})')
    for b in ('0-20','20-70','70-90'):
        e=np.array(out['peer'].get(b,[]))
        if len(e): print(f'  single-peer cars, peer turned {b:>5} deg: n={len(e):5d}  median err {np.median(e):5.1f}  share>45 {np.mean(e>45):.2f}')
    for o in ('par','perp'):
        e=np.array(out['ego'].get(o,[]))
        if len(e): print(f'  ego-visible cars, {o:4s}: n={len(e):6d}  median err {np.median(e):5.1f}  share>45 {np.mean(e>45):.2f}')
