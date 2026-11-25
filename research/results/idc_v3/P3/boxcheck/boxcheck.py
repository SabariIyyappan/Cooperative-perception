import pickle, sys, numpy as np
from shapely.geometry import Polygon
P3='/home/wencen/cav_research/results/idc_v3/P3/'
L=pickle.load(open(P3+'labels_v3_suite.pkl','rb'))['frames']
def geo(c):
    b=c[:4,:2]; ctr=b.mean(0)
    e1=b[1]-b[0]; e2=b[2]-b[1]
    l1,l2=np.linalg.norm(e1),np.linalg.norm(e2)
    long=e1 if l1>=l2 else e2
    yaw=np.degrees(np.arctan2(long[1],long[0]))%180   # axis heading, mod 180
    return ctr,max(l1,l2),min(l1,l2),yaw,Polygon(b)
def dyaw(a,b):
    d=abs(a-b)%180; return min(d,180-d)
models=sys.argv[1:]
for m in models:
    F=pickle.load(open(P3+f'dumps/{m}/noise_0/frames.pkl','rb'))['frames']
    rows=[]
    for fr in F:
        lab=L.get(tuple(fr['key']))
        if lab is None: continue
        info={o['id']:o for o in lab['objects']}
        keep=fr['pred_score']>=0.2
        pc=fr['pred_corners'][keep]
        if len(pc)==0: pg=[]
        else: pg=[geo(c) for c in pc]
        for gid,gc in zip(fr['gt_ids'],fr['gt_corners']):
            o=info.get(int(gid))
            if o is None or o['is_cav']: continue
            g=geo(gc)
            kind='IDC' if o['idc'] else ('peeronly' if (o['hidden'] and o['n_peers']>=1) else 'ego-visible')
            relyaw=dyaw(g[3],0.0)  # ego frame: x forward -> angle to ego axis
            orient='perp' if relyaw>45 else 'parallel'
            if not pg: rows.append((kind,orient,np.inf,np.nan,np.nan,np.nan,0.0)); continue
            d=[np.linalg.norm(p[0]-g[0]) for p in pg]; k=int(np.argmin(d))
            p=pg[k]
            iou=p[4].intersection(g[4]).area/max(p[4].union(g[4]).area,1e-9) if d[k]<=2 else 0
            rows.append((kind,orient,d[k],dyaw(p[3],g[3]),p[1]-g[1],p[2]-g[2],iou))
    R=np.array(rows,dtype=object)
    print(f'\n=== {m}')
    print(f"{'subset':24s} {'n':>6s} {'hit2m':>6s} | among 2m hits: {'IoU>=.5':>7s} {'medCtr':>6s} {'medYawErr':>9s} {'yaw>45':>6s} {'medDlen':>7s} {'medDwid':>7s}")
    for kind in ('IDC','peeronly','ego-visible'):
        for orient in ('parallel','perp'):
            s=R[(R[:,0]==kind)&(R[:,1]==orient)]
            if len(s)==0: continue
            d=s[:,2].astype(float); h=s[d<=2]
            if len(h)==0: print(kind,orient,len(s),'no hits'); continue
            ye=h[:,3].astype(float); iou=h[:,6].astype(float)
            print(f"{kind+' '+orient:24s} {len(s):6d} {np.mean(d<=2):6.2f} | {np.mean(iou>=.5):14.2f} {np.median(h[:,2].astype(float)):6.2f} {np.median(ye):9.1f} {np.mean(ye>45):6.2f} {np.median(h[:,4].astype(float)):7.2f} {np.median(h[:,5].astype(float)):7.2f}")
