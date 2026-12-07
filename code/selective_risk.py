import os,glob,json,numpy as np,warnings; warnings.filterwarnings("ignore")
import sim2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import beta
H=os.path.expanduser("~/mnt/")
ff=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); y_ff=np.array([0 if os.path.basename(f).startswith("Female") else 1 for f in ff])
M=sim2.meta_utk(); y_u=np.array([m["male"] for m in M]); y=np.concatenate([y_ff,y_u]); NF=len(ff); NU=len(M)
FF=np.arange(NF); UT=np.arange(NF,NF+NF*0+NU+NF-NF)
UT=np.arange(NF,NF+NU)
sizes=[8,10,12,16,20,26,36,48,72]
LG={s:np.load(f"logit_gender_{s}.npy") for s in sizes}
FE={s:np.load(f"feats_gender_{s}.npy").astype(np.float32) for s in sizes}
# ---------- B. selective risk control, image-level ----------
def cp_up(k,n,d): return 1.0 if k>=n else beta.ppf(1-d,k+1,n-k)
taus=np.linspace(0.5,0.995,100)[::-1]
def conf_cor(s,idx,rep):
    lg=LG[s][idx,rep]; p=1/(1+np.exp(-lg)); return np.maximum(p,1-p),((lg>0)==y[idx])
def choose(c,k,alpha,delta,minn=20):
    best=None
    for t in taus:
        m=c>=t; n=int(m.sum())
        if n<minn: continue
        if cp_up(n-int(k[m].sum()),n,delta)>alpha: break
        best=t
    return best
def evalt(c,k,t):
    if t is None: return 0.0,np.nan
    m=c>=t; return m.mean(),((1-k[m].mean()) if m.sum() else np.nan)
rng=np.random.default_rng(5); resB={}
for alpha in (0.10,0.05):
    print(f"== B1 within-UTKFace, image-level splits, alpha={alpha}, delta=0.10, 400 splits")
    rows=[]
    for s in sizes:
        cov=[];err=[];viol=0;nn=0;gv=0;gn=0;gcov=[];gerr=[]
        for r in range(400):
            perm=rng.permutation(NU); ci=UT[perm[:NU//2]]; ti=UT[perm[NU//2:]]
            rep=rng.integers(0,2,NU)  # one random copy per image
            c1,k1=conf_cor(s,ci,rep[:len(ci)]); c2,k2=conf_cor(s,ti,rep[len(ci):len(ci)+len(ti)])
            t=choose(c1,k1,alpha,0.1)
            if t is None: nn+=1
            else:
                a,b=evalt(c2,k2,t); cov.append(a); err.append(b); viol+=(b>alpha)
            # global tau from 72px
            c72,k72=conf_cor(72,ci,rep[:len(ci)]); tg=choose(c72,k72,alpha,0.1); a,b=evalt(c2,k2,tg)
            if tg is not None and not np.isnan(b): gcov.append(a); gerr.append(b); gv+=(b>alpha); gn+=1
        n=len(cov); rows.append([s,np.mean(cov) if n else 0,np.nanmean(err) if n else np.nan,viol/max(n,1),nn/400,np.mean(gcov),np.nanmean(gerr),gv/max(gn,1)])
        print("px %2d | size-cond cov %.2f err %.3f viol %.2f none %.2f | global72 cov %.2f err %.3f viol %.2f"%tuple(rows[-1]))
    resB[f"B1_{alpha}"]=rows
    print(f"== B2 cross-dataset: calibrate on UTKFace (all), test on FairFace, alpha={alpha}; mean over 200 copy draws")
    rows=[]
    for s in sizes:
        covs=[];errs=[]
        for r in range(200):
            rep=rng.integers(0,2,NU); c1,k1=conf_cor(s,UT,rep); t=choose(c1,k1,alpha,0.1)
            repf=rng.integers(0,2,NF); c2,k2=conf_cor(s,FF,repf); a,b=evalt(c2,k2,t); covs.append(a); errs.append(b)
        rows.append([s,np.mean(covs),np.nanmean(errs),np.mean(np.array(errs)>alpha)]); print("px %2d | cov %.2f err %.3f  P(err>alpha) %.2f"%tuple(rows[-1]))
    resB[f"B2_{alpha}"]=rows
json.dump(resB,open("resB.json","w"))
