import pickle, sys, numpy as np
P3='/home/wencen/cav_research/results/idc_v3/P3/'
L=pickle.load(open(P3+'labels_v3_suite.pkl','rb'))['frames']
def yaw(c):
    b=c[:4,:2]; e1=b[1]-b[0]; e2=b[2]-b[1]
    v=e1 if np.linalg.norm(e1)>=np.linalg.norm(e2) else e2
    return np.degrees(np.arctan2(v[1],v[0]))%180
def d180(a,b):
    d=abs(a-b)%180; return min(d,180-d)
for m in sys.argv[1:]:
    F=pickle.load(open(P3+f'dumps/{m}/noise_0/frames.pkl','rb'))['frames']
    rows=[]
    for fr in F:
        lab=L.get(tuple(fr['key']))
        if lab is None: continue
        info={o['id']:o for o in lab['objects']}
        cav=[str(c) for c in fr['cav_id_list']]
        pose=fr['lidar_pose']   # x y z roll yaw pitch ? check
        keep=fr['pred_score']>=0.2; pc=fr['pred_corners'][keep]
        if len(pc)==0: continue
        pctr=pc[:,:4,:2].mean(1)
        for gid,gc in zip(fr['gt_ids'],fr['gt_corners']):
            o=info.get(int(gid))
            if o is None or not o['idc'] or len(o['peers'])!=1: continue
            p=str(o['peers'][0])
            if p not in cav: continue
            j=cav.index(p)
            d=np.linalg.norm(pctr-gc[:4,:2].mean(0),axis=1); k=int(np.argmin(d))
            if d[k]>2: continue
            peer_rel=d180(pose[j][4],pose[0][4])
            rows.append((peer_rel, d180(yaw(pc[k]),yaw(gc))))
    R=np.array(rows)
    print(f'\n=== {m}  ({len(R)} IDC hits within 2 m, witness peer in the frame)')
    for lo,hi in ((0,20),(20,70),(70,90.1)):
        s=R[(R[:,0]>=lo)&(R[:,0]<hi)]
        if len(s): print(f'peer turned {lo:>2}-{int(hi):>2} deg vs ego: n={len(s):4d}  median heading error {np.median(s[:,1]):5.1f} deg, share >45 deg {np.mean(s[:,1]>45):.2f}')
