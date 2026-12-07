import os,glob,json,numpy as np,warnings; warnings.filterwarnings("ignore")
import sim2
from sklearn.linear_model import LogisticRegression
from scipy.stats import beta
H=os.path.expanduser("~/mnt/")
ff=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); y_ff=np.array([0 if os.path.basename(f).startswith("Female") else 1 for f in ff])
M=sim2.meta_utk(); y_u=np.array([m["male"] for m in M]); y=np.concatenate([y_ff,y_u]); NF=len(ff); NU=len(M)
sizes=[8,10,12,16,20,26,36,48,72]
L={s:np.load(f"logit_gender_{s}.npy") for s in sizes}  # (733,2) logit male-female
F={s:np.load(f"feats_gender_{s}.npy").astype(np.float32) for s in sizes}
sets={"FairFace":np.arange(NF),"UTKFace":np.arange(NF,NF+NU)}
out={}
print("== A. accuracy by size, two datasets (mean over 2 copies; 95% image-bootstrap CI)")
rng=np.random.default_rng(0)
for nm,ix in sets.items():
    for s in [0]+sizes:
        lg=np.load(f"logit_gender_{s}.npy")[ix]; c=((lg>0)==y[ix][:,None]).mean(1)
        bs=[c[rng.integers(0,len(ix),len(ix))].mean() for _ in range(1000)]
        out[(nm,s)]=(c.mean(),*np.percentile(bs,[2.5,97.5]))
        print(nm,s,"%.3f [%.3f,%.3f]"%out[(nm,s)])
json.dump({f"{k[0]}_{k[1]}":v for k,v in out.items()},open("accA.json","w"))
