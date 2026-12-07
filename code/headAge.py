import numpy as np, json, sim2
from sklearn.linear_model import Ridge
M=sim2.meta_utk(); ta=np.array([m["age"] for m in M]); N=len(ta); sizes=[12,16,26]
F={s:np.load(f"feats_age_{s}.npy").astype(np.float32) for s in sizes+[0]}; L={s:np.load(f"logit_age_{s}.npy") for s in sizes+[0]}
print("raw out sample",L[0][:3,0],ta[:3])
edges=[13,18,35,55]; b=lambda a:np.digitize(a,edges)
def metr(p,t):
    ch=t<13; old=(t>60)&(t<=90); ok=t<=90
    return dict(mae=np.abs(p-t)[ok].mean(),child=np.abs(p-t)[ch].mean(),old=np.abs(p-t)[old].mean(),bacc=(b(p)==b(t))[ok].mean(),c2a=(b(p[ch])>=2).mean())
res={}
for name,alpha in [("base",None),("ridge1e3",1e3),("ridge1e4",1e4),("ridge1e5",1e5)]:
    acc={s:[] for s in sizes}
    for r in range(8):
        rng=np.random.default_rng(r); perm=rng.permutation(N); folds=[perm[:N//2],perm[N//2:]]
        for k in range(2):
            te,tr=folds[k],folds[1-k]
            if alpha:
                tri=tr[ta[tr]<=90]; X=np.concatenate([F[s][tri].reshape(-1,1536) for s in sizes]+[F[0][tri].reshape(-1,1536)])
                Y=np.concatenate([np.repeat(ta[tri],2) for s in sizes]+[ta[tri]]); mu=X.mean(0); sd=X.std(0)+1e-6
                m=Ridge(alpha=alpha).fit((X-mu)/sd,Y)
            for s in sizes:
                p=L[s][te].reshape(-1) if not alpha else m.predict((F[s][te].reshape(-1,1536)-mu)/sd)
                acc[s].append(metr(p,np.repeat(ta[te],2)))
    res[name]={s:{k:round(float(np.mean([d[k] for d in v])),3) for k in v[0]} for s,v in acc.items()}
    print(name,{s:(round(v['mae'],1),round(v['child'],1),round(v['old'],1),round(100*v['bacc']),round(100*v['c2a'])) for s,v in res[name].items()},flush=True)
json.dump(res,open("resA_age_head.json","w"))
