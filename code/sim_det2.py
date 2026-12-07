#!/usr/bin/env python3
"""Extended face-detection simulation: ROI jitter sensitivity, neighbour/distractor faces, empty scenes, raw scores for threshold sweeps.
Usage: python3 sim_det2.py SIZE [SIZE...]   (float TFLite, CPU; synthetic scenes; NOT a board measurement)"""
import os, sys, json, glob, time, cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter
H=os.path.expanduser("~/mnt/"); W,Hh=1920,1080
it=Interpreter(model_path=H+"vision-ai-models/models/tflite/face_yolov8n_float32.tflite",num_threads=4); it.allocate_tensors()
ii=it.get_input_details()[0]["index"]; oi=it.get_output_details()[0]["index"]
def detect(b640,conf=0.1):
    x=cv2.cvtColor(b640,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    it.set_tensor(ii,np.ascontiguousarray(x.transpose(2,0,1)[None])); it.invoke(); o=it.get_tensor(oi)[0]
    sc=o[4]; m=sc>=conf
    if not m.any(): return []
    b=o[:4,m].T; s=sc[m]; sz=640.0 if b.max()>2 else 1.0
    xy=np.stack([(b[:,0]-b[:,2]/2)*640/sz,(b[:,1]-b[:,3]/2)*640/sz,b[:,2]*640/sz,b[:,3]*640/sz],1)
    k=cv2.dnn.NMSBoxes(xy.tolist(),s.tolist(),conf,0.5)
    return [(xy[i,0],xy[i,1],xy[i,0]+xy[i,2],xy[i,1]+xy[i,3],float(s[i])) for i in np.array(k).flatten()]
def bg(rng):
    base=np.linspace(rng.uniform(60,140),rng.uniform(100,200),W,dtype=np.float32)[None,:,None]*np.ones((Hh,1,3),np.float32)
    img=base+rng.normal(0,6,(Hh,W,3)).astype(np.float32)
    for _ in range(12):
        x,y=int(rng.integers(0,W-200)),int(rng.integers(0,Hh-200)); ww,hh=int(rng.integers(60,400)),int(rng.integers(60,400)); img[y:y+hh,x:x+ww]+=rng.uniform(-40,40,3)
    return cv2.GaussianBlur(np.clip(img,0,255).astype(np.uint8),(0,0),3)
def paste(scene,chip,cx,cy,n):
    c=cv2.resize(chip,(n,n),interpolation=cv2.INTER_AREA); x0,y0=int(cx-n/2),int(cy-n/2)
    if x0<0 or y0<0 or x0+n>W or y0+n>Hh: return
    yy,xx=np.mgrid[0:n,0:n]; r=np.hypot((xx-n/2)/(n/2),(yy-n/2)/(n/2)); a=np.clip((1.0-r)/0.25,0,1)[...,None]
    sl=scene[y0:y0+n,x0:x0+n].astype(np.float32); scene[y0:y0+n,x0:x0+n]=(a*c+(1-a)*sl).astype(np.uint8)
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); i=ix*iy
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
def rec(dets,gt): return [(round(float(iou(d[:4],gt)),3),round(float(d[4]),3),round(float(d[2]-d[0]),1)) for d in sorted(dets,key=lambda d:-d[4])[:10]]
def roi_for(fp,cx,cy,rng,jit):
    bh=fp*11.3; side=int(max(fp*3.2,bh*.38)*1.35)
    rcx=cx+rng.uniform(-jit,jit)*fp; rcy=cy+1.52*fp+rng.uniform(-jit,jit)*fp
    x1=int(np.clip(rcx-side/2,0,W-side)); y1=int(np.clip(rcy-side/2,0,Hh-side)); return x1,y1,side
def run_roi(sc,x1,y1,side):
    roi=sc[y1:y1+side,x1:x1+side]; return detect(cv2.resize(roi,(640,640),interpolation=cv2.INTER_CUBIC)),640/side
chips=[cv2.imread(f) for f in sorted(glob.glob(H+"test_gender_diverse/*.jpg"))[:100]]
out="res2_det.json"; R=json.load(open(out)) if os.path.exists(out) else {}
for fp in [int(a) for a in sys.argv[1:]]:
    t=time.time(); n=max(6,int(round(fp*1.3))); rng=np.random.default_rng(500+fp); rows=dict(whole=[],roi03=[],roi06=[],roi10=[],d_whole=[],d_roi=[],empty_whole=[],empty_roi=[])
    bh=fp*11.3; side=int(max(fp*3.2,bh*.38)*1.35)
    for ci,chip in enumerate(chips):
        cx=rng.uniform(side*1.5,W-side*1.5); cy=rng.uniform(side*1.2,Hh-side*1.2)
        sc=bg(rng); paste(sc,chip,cx,cy,n); gt=(cx-fp/2,cy-fp/2,cx+fp/2,cy+fp/2)
        d=detect(cv2.resize(sc,(640,640),interpolation=cv2.INTER_AREA)); k=(640/W,640/Hh)
        rows["whole"].append(rec(d,(gt[0]*k[0],gt[1]*k[1],gt[2]*k[0],gt[3]*k[1])))
        for tag,j in (("roi03",.3),("roi06",.6),("roi10",1.0)):
            x1,y1,sd=roi_for(fp,cx,cy,rng,j); d,s=run_roi(sc,x1,y1,sd)
            rows[tag].append(rec(d,((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s)))
        # distractors: neighbour at 2.5-4 face widths (same size) + 3 random faces
        sc2=sc.copy(); sg=rng.choice([-1,1]); paste(sc2,chips[(ci+7)%100],cx+sg*rng.uniform(2.5,4.0)*fp,cy+rng.uniform(-.3,.3)*fp,n)
        for _ in range(3): paste(sc2,chips[int(rng.integers(0,100))],rng.uniform(100,W-100),rng.uniform(100,Hh-100),int(n*rng.uniform(.6,1.6)))
        d=detect(cv2.resize(sc2,(640,640),interpolation=cv2.INTER_AREA)); rows["d_whole"].append(rec(d,(gt[0]*k[0],gt[1]*k[1],gt[2]*k[0],gt[3]*k[1])))
        x1,y1,sd=roi_for(fp,cx,cy,rng,.3); d,s=run_roi(sc2,x1,y1,sd); rows["d_roi"].append(rec(d,((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s)))
        # empty scene (no face at all)
        e=bg(rng); d=detect(cv2.resize(e,(640,640),interpolation=cv2.INTER_AREA)); rows["empty_whole"].append([round(x[4],3) for x in d][:5])
        x1,y1,sd=roi_for(fp,cx,cy,rng,.3); d,s=run_roi(e,x1,y1,sd); rows["empty_roi"].append([round(x[4],3) for x in d][:5])
    R[str(fp)]=rows; json.dump(R,open(out,"w")); print(fp,round(time.time()-t),"s",flush=True)
