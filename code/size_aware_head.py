import os,glob,json,numpy as np,warnings,time; warnings.filterwarnings("ignore")
import sim2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
H=os.path.expanduser("~/mnt/")
ff=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); y_ff=np.array([0 if os.path.basename(f).startswith("Female") else 1 for f in ff])
M=sim2.meta_utk(); y_u=np.array([m["male"] for m in M]); y=np.concatenate([y_ff,y_u]); NF=len(ff); NU=len(M)
FF=np.arange(NF); UT=np.arange(NF,NF+NU)
sizes=[8,10,12,16,20,26,36,48,72]; train_sizes=[8,16,36,72]; unseen=[10,12,20,26,48]
FE={s:np.load(f"feats_gender_{s}.npy").astype(np.float32) for s in sizes}; FE[0]=np.load("feats_gender_0.npy").astype(np.float32)
LG={s:np.load(f"logit_gender_{s}.npy") for s in sizes}
def z(s): return (np.log2(s if s>0 else 112)-np.log2(24))/1.5
def build(idx,ss,mode):
    X=[];Y=[]
    for s in ss:
        f=FE[s][idx]; K=f.shape[1]
        for k in range(K):
            fk=f[:,k,:]; zz=z(s)
            if mode=="aware": fk=np.concatenate([fk,fk*zz,np.full((len(idx),1),zz,np.float32)],1)
            X.append(fk); Y.append(y[idx])
    return np.concatenate(X),np.concatenate(Y)
def featx(idx,s,k,mode):
    fk=FE[s][idx][:,k,:] if FE[s].shape[1]>1 else FE[s][idx][:,0,:]
    if mode=="aware": fk=np.concatenate([fk,fk*z(s),np.full((len(idx),1),z(s),np.float32)],1)
    return fk
def fit(Xtr,ytr,C):
    sc=StandardScaler().fit(Xtr); m=LogisticRegression(C=C,max_iter=300).fit(sc.transform(Xtr),ytr); return sc,m
def acc(sc,m,idx,s,mode):
    a=[]
    for k in range(2): a.append((m.predict(sc.transform(featx(idx,s,k,mode)))==y[idx]).mean())
    return np.mean(a)
res={}
# UTK 5-fold by image: train on UTK-fold-train at train sizes; test on UTK-fold-test (all sizes) ; and FairFace (all sizes; trained on all UTK)
rng=np.random.default_rng(3); perm=rng.permutation(NU); folds=np.array_split(perm,5)
for C in (1e-4,1e-3):
  for mode in ("global","aware"):
    t0=time.time(); r_u={s:[] for s in sizes}
    for f in range(5):
        te=UT[folds[f]]; tr=UT[np.concatenate([folds[g] for g in range(5) if g!=f])]
        X,Yy=build(tr,train_sizes,mode); sc,m=fit(X,Yy,C)
        for s in sizes: r_u[s].append(acc(sc,m,te,s,mode))
    X,Yy=build(UT,train_sizes,mode); sc,m=fit(X,Yy,C)
    r_f={s:acc(sc,m,FF,s,mode) for s in sizes}
    res[f"{mode}_C{C}"]=dict(utk={s:float(np.mean(r_u[s])) for s in sizes},ff={s:float(r_f[s]) for s in sizes})
    print(mode,C,"%.0fs"%(time.time()-t0)); print("  UTK-cv ",{s:round(float(np.mean(r_u[s])),3) for s in sizes}); print("  FairFace",{s:round(float(r_f[s]),3) for s in sizes},flush=True)
base_u={s:float(((LG[s][UT]>0)==y[UT][:,None]).mean()) for s in sizes}; base_f={s:float(((LG[s][FF]>0)==y[FF][:,None]).mean()) for s in sizes}
res["v9_head"]=dict(utk=base_u,ff=base_f); print("v9 head UTK",{s:round(v,3) for s,v in base_u.items()}); print("v9 head FF ",{s:round(v,3) for s,v in base_f.items()})
json.dump(res,open("resC.json","w"))
