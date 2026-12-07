import numpy as np, json, glob, sim2, sim_demo as S
from sklearn.linear_model import LogisticRegression
M=sim2.meta_utk(); nff=200
fs=sorted(glob.glob(S.H+"test_gender_diverse/*.jpg"))
y=np.array([1 if "Male" in f.split("/")[-1].split("_")[0] and not f.split("/")[-1].startswith("Female") else 0 for f in fs]+[m["male"] for m in M])
sizes=[8,12,16,26,36]
F={s:np.load(f"feats_gender_{s}.npy").astype(np.float32) for s in sizes}; F[0]=np.load("feats_gender_0.npy").astype(np.float32)
L={s:np.load(f"logit_gender_{s}.npy") for s in sizes+[0]}
N=len(y); isutk=np.arange(N)>=nff
def acc(p,yy): 
    pr=p>0; return (pr==yy).mean(), (pr[yy==1]).mean() if (yy==1).any() else np.nan, (~pr[yy==0]).mean() if (yy==0).any() else np.nan
res={}
def run(method,C=None,reps=10):
    out={s:[] for s in sizes}
    for r in range(reps):
        rng=np.random.default_rng(r); perm=rng.permutation(N); folds=[perm[:N//2],perm[N//2:]]
        for k in range(2):
            te=folds[k]; tr=folds[1-k]
            X=np.concatenate([F[s][tr].reshape(-1,1536) for s in sizes]+[F[0][tr].reshape(-1,1536)])
            Y=np.concatenate([np.repeat(y[tr],2) for s in sizes]+[y[tr]])
            if method=="logreg":
                mu=X.mean(0); sd=X.std(0)+1e-6; clf=LogisticRegression(C=C,max_iter=300).fit((X-mu)/sd,Y)
            for s in sizes:
                ft=F[s][te].reshape(-1,1536); yt=np.repeat(y[te],2); ut=np.repeat(isutk[te],2)
                if method=="base": z=L[s][te].reshape(-1)
                elif method=="thr":
                    # balanced threshold: maximise balanced accuracy on train
                    lt=L[s][tr].reshape(-1); yy=np.repeat(y[tr],2); cands=np.linspace(-4,6,101)
                    best=max(cands,key=lambda t:((lt[yy==1]>t).mean()+(lt[yy==0]<=t).mean())); z=L[s][te].reshape(-1)-best
                else: z=clf.decision_function((ft-mu)/sd)
                a=acc(z[ut],yt[ut]); out[s].append(a)
    return {s:np.nanmean(np.array(v),0).round(4).tolist() for s,v in out.items()}
for name,C in [("base",None),("thr",None),("logreg",0.001),("logreg",0.01),("logreg",0.1)]:
    key=f"{name}{'' if C is None else '_C'+str(C)}"; res[key]=run(name,C,reps=5 if name=="logreg" else 10); print(key,{s:[round(100*x,1) for x in v] for s,v in res[key].items()},flush=True)
json.dump(res,open("resA_gender_head.json","w"))
