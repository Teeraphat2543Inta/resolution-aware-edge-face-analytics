#!/usr/bin/env python3
"""Extended float-model simulation (not a board measurement). Usage: python3 sim2.py TASK [sizes...]
TASK: gutk | autk | abl | det   (results appended to res2_<task>.json; resumable per size/condition)"""
import os, sys, json, glob, time, cv2, numpy as np
import sim_demo as S
H=S.H
def meta_utk():
    fs=sorted(glob.glob(H+"test_all_ages/*.jpg"))+sorted(glob.glob(H+"test_children/*.jpg")); M=[]
    for f in fs:
        p=os.path.basename(f).split("_")
        try: M.append(dict(f=f,age=float(p[0]),male=1 if int(p[1])==0 else 0,race=int(p[2])))
        except Exception: pass
    return M
SEV={"clean":dict(sig=0,q=None,blur=0),"default":dict(sig=3,q=85,blur=0),"harsh":dict(sig=8,q=60,blur=.8)}
def degrade2(img,fp,rng,sev="default"):
    cfg=SEV[sev]; n=max(6,int(round(fp*1.3))); h,w=img.shape[:2]
    sc=rng.uniform(.92,1.08); rot=rng.uniform(-5,5); dx,dy=rng.uniform(-.06,.06,2)*w
    M=cv2.getRotationMatrix2D((w/2,h/2),rot,1/sc); M[:,2]+=(dx,dy)
    sh=cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
    s=cv2.resize(sh,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)
    if cfg["blur"]: s=cv2.GaussianBlur(s,(0,0),cfg["blur"])
    if cfg["sig"]: s=np.clip(s+rng.normal(0,cfg["sig"],s.shape),0,255)
    s=s.astype(np.uint8)
    if cfg["q"]:
        ok,b=cv2.imencode(".jpg",s,[cv2.IMWRITE_JPEG_QUALITY,cfg["q"]]); s=cv2.imdecode(b,1)
    return s
def load(f): return json.load(open(f)) if os.path.exists(f) else {}
def task_cls(task,sizes,K=3):
    M=meta_utk(); out=f"res2_{task}.json"; R=load(out); R["meta"]=[{k:v for k,v in m.items() if k!="f"} for m in M]
    imgs=[cv2.imread(m["f"]) for m in M]; fn=S.pmale if task=="gutk" else S.age
    for fp in sizes:
        if str(fp) in R: continue
        t=time.time(); rng=np.random.default_rng(1000+fp); P=[]
        for im in imgs:
            if fp==0: P.append([fn(im)])
            else: P.append([fn(degrade2(im,fp,rng)) for _ in range(K)])
        R[str(fp)]=P; json.dump(R,open(out,"w")); print(task,fp,round(time.time()-t),"s",flush=True)
def task_abl(sizes):
    out="res2_abl.json"; R=load(out)
    fs=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); imgs=[(cv2.imread(p),1 if os.path.basename(p).startswith("Male") else 0) for p in fs]
    for fp in sizes:
        for sev in SEV:
            key=f"{fp}_{sev}"
            if key in R: continue
            rng=np.random.default_rng(fp*7); ok=[]
            for im,y in imgs:
                ps=[S.pmale(degrade2(im,fp,rng,sev)) for _ in range(3)]; ok+=[(p>.5)==bool(y) for p in ps]
            R[key]=float(np.mean(ok)); print("abl",key,R[key],flush=True)
    json.dump(R,open(out,"w"))
if __name__=="__main__":
    t=sys.argv[1]; a=[int(x) for x in sys.argv[2:]]
    if t in("gutk","autk"): task_cls(t,a)
    elif t=="abl": task_abl(a)
