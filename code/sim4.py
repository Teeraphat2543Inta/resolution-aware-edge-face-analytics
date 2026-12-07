#!/usr/bin/env python3
"""Paired design ablation on UTKFace gender: enlargement interpolation and flip-TTA. Same degraded image for every config.
Usage: python3 sim4.py SIZE REP   (results appended to res4_interp.json)"""
import sys, os, json, cv2, numpy as np
import sim_demo as S, sim2
size,rep=int(sys.argv[1]),int(sys.argv[2])
M=sim2.meta_utk(); imgs=[cv2.imread(m["f"]) for m in M]; y=np.array([m["male"] for m in M])
MEAN,STD=S.MEAN,S.STD
def prep(bgr,interp):
    h,w=bgr.shape[:2]; it=cv2.INTER_AREA if max(h,w)>224 else interp
    r=cv2.cvtColor(cv2.resize(bgr,(224,224),interpolation=it),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return np.ascontiguousarray(((r-MEAN)/STD).transpose(2,0,1)[None])
def pm(x):
    l=S.G.run(None,{S.G.get_inputs()[0].name:x})[0][0]; e=np.exp(l-l.max()); return float((e/e.sum())[1])
cfgs=["nearest","linear","cubic","lanczos","cubic+flipTTA"]; P={c:[] for c in cfgs}
rng=np.random.default_rng(7000+size*10+rep)
for im in imgs:
    d=sim2.degrade2(im,size,rng)
    P["nearest"].append(pm(prep(d,cv2.INTER_NEAREST))); P["linear"].append(pm(prep(d,cv2.INTER_LINEAR)))
    P["cubic"].append(pm(prep(d,cv2.INTER_CUBIC))); P["lanczos"].append(pm(prep(d,cv2.INTER_LANCZOS4)))
    P["cubic+flipTTA"].append(0.5*(P["cubic"][-1]+pm(prep(cv2.flip(d,1),cv2.INTER_CUBIC))))
f="res4_interp.json"; R=json.load(open(f)) if os.path.exists(f) else {}
R[f"{size}_{rep}"]={c:P[c] for c in cfgs}; R["y"]=y.tolist(); json.dump(R,open(f,"w"))
for c in cfgs: print(size,rep,c,round(float(((np.array(P[c])>.5)==(y==1)).mean()),3))
