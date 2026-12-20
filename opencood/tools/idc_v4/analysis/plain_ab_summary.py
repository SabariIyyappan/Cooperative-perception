"""AP-gap test A3 (DECISIONS 11): AP@0.7 per background, town and scene, with a paired scene bootstrap.
Run from CoAlign/ after plain_ab_eval.sh (env coalign): python opencood/tools/idc_v4/analysis/plain_ab_summary.py"""
import pickle,numpy as np,collections,sys
sys.path.insert(0,'.')
from opencood.tools.idc_v3.metrics_v3 import voc_ap,voc_ap_sorted
def L(p): return pickle.load(open(p,'rb'))['frames']
T={a:L(f'../results/idc_v4/plain_ab/{a}/fusion_noBA/noise_0/frames.pkl') for a in('base','close','dense')}
T['old']=L('../results/idc_v3/G1/plain_dumps/fusion_noBA/noise_0/frames.pkl')
def scenes(fr):
    d=collections.defaultdict(lambda:[[],[],0,[],0])
    for f in fr:
        s=d[f['key'][0]]; m=f['matches'][0.7]
        s[0]+=list(m['score']); s[1]+=list(m['tp']); s[2]+=len(f['gt_ids']); s[4]+=1
        e=f['lidar_pose_clean'][0]; c=f['gt_corners'][:,:4,:2].mean(1)
        s[3]+=list(np.linalg.norm(c,axis=1))
    return d
S={a:scenes(f) for a,f in T.items()}
def ap(d,ks):
    s=np.concatenate([d[k][0] for k in ks]);t=np.concatenate([d[k][1] for k in ks]).astype(float)
    return voc_ap(s,t,1-t,sum(d[k][2] for k in ks))
for a,d in S.items():
    ks=sorted(d); print(a,len(ks),'frames',sum(d[k][4] for k in ks),'AP %.4f'%ap(d,ks),'gt/frame %.1f'%(sum(d[k][2] for k in ks)/sum(d[k][4] for k in ks)),'median gt range %.0f'%np.median(np.concatenate([d[k][3] for k in ks])))
    for t in ('Town03','Town04','Town05','Town10HD'):
        k2=[k for k in ks if k.split('_')[1]==t]
        if k2: print('   ',t,len(k2),'%.3f'%ap(d,k2),[f'{ap(d,[k]):.2f}' for k in k2])
ks=sorted(S['base']); assert all(sorted(S[a])==ks for a in('close','dense'))
P={}
for a in('base','close','dense'):
    d=S[a]; s=np.concatenate([d[k][0] for k in ks]);t=np.concatenate([d[k][1] for k in ks]).astype(float)
    i=np.concatenate([[j]*len(d[k][0]) for j,k in enumerate(ks)]); o=np.argsort(-s,kind='stable')
    P[a]=(t[o],1-t[o],i[o].astype(int),np.array([d[k][2] for k in ks]))
rng=np.random.default_rng(303); R=[]
for _ in range(2000):
    w=np.bincount(rng.integers(0,20,20),minlength=20).astype(float)
    R.append([voc_ap_sorted(P[a][0],P[a][1],w[P[a][2]],float(w@P[a][3])) for a in P])
R=np.array(R); q=lambda x:np.round(np.percentile(x,[2.5,97.5]),3)
for j,a in enumerate(P): print(a,'CI',q(R[:,j]),'P(gap<=.05)=%.2f'%(R[:,j]>=.865).mean())
print('close-base',q(R[:,1]-R[:,0]),'dense-base',q(R[:,2]-R[:,0]))
