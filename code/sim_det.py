#!/usr/bin/env python3
"""Float face-detector simulation: whole-frame-downscale (test_11 style) vs head-ROI-upscale (test_12 style).
Synthetic scenes (real face chips pasted on a synthetic background). Float TFLite, CPU. NOT a board measurement."""
import os, glob, json, time, cv2, numpy as np
from ai_edge_litert.interpreter import Interpreter
H=os.path.expanduser("~/mnt/"); SIZES=[8,10,12,16,18,20,26,30,36,48,72,100]
it=Interpreter(model_path=H+"vision-ai-models/models/tflite/face_yolov8n_float32.tflite",num_threads=2); it.allocate_tensors()
ii=it.get_input_details()[0]["index"]; oi=it.get_output_details()[0]["index"]
def detect(bgr640,conf=0.3):
    x=cv2.cvtColor(bgr640,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    it.set_tensor(ii,np.ascontiguousarray(x.transpose(2,0,1)[None])); it.invoke()
    o=it.get_tensor(oi)[0]  # 5,8400
    sc=o[4]; m=sc>=conf
    if not m.any(): return []
    b=o[:4,m].T; s=sc[m]; sz=640.0 if b.max()>2 else 1.0
    xy=np.stack([(b[:,0]-b[:,2]/2)*640/sz,(b[:,1]-b[:,3]/2)*640/sz,b[:,2]*640/sz,b[:,3]*640/sz],1)
    k=cv2.dnn.NMSBoxes(xy.tolist(),s.tolist(),conf,0.5)
    return [(xy[i,0],xy[i,1],xy[i,0]+xy[i,2],xy[i,1]+xy[i,3],float(s[i])) for i in np.array(k).flatten()]
def bg(rng,w,h):
    base=np.linspace(rng.uniform(60,140),rng.uniform(100,200),w,dtype=np.float32)[None,:,None]*np.ones((h,1,3),np.float32)
    img=base+rng.normal(0,6,(h,w,3)).astype(np.float32)
    for _ in range(12):
        x,y=int(rng.integers(0,w-200)),int(rng.integers(0,h-200)); ww,hh=int(rng.integers(60,400)),int(rng.integers(60,400))
        img[y:y+hh,x:x+ww]+=rng.uniform(-40,40,3)
    return cv2.GaussianBlur(np.clip(img,0,255).astype(np.uint8),(0,0),3)
def paste(scene,chip,cx,cy,n):
    c=cv2.resize(chip,(n,n),interpolation=cv2.INTER_AREA); x0,y0=int(cx-n/2),int(cy-n/2)
    yy,xx=np.mgrid[0:n,0:n]; r=np.hypot((xx-n/2)/(n/2),(yy-n/2)/(n/2)); a=np.clip((1.0-r)/0.25,0,1)[...,None]
    sl=scene[y0:y0+n,x0:x0+n].astype(np.float32); scene[y0:y0+n,x0:x0+n]=(a*c+(1-a)*sl).astype(np.uint8)
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); i=ix*iy
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
fs=sorted(glob.glob(H+"test_gender_diverse/*.jpg"))[:100]; chips=[cv2.imread(f) for f in fs]
import sys
W,Hh=1920,1080; R=json.load(open("sim_det.json")) if os.path.exists("sim_det.json") else {"sizes":SIZES,"n":len(chips)}
SEL=[int(x) for x in sys.argv[1:]] or SIZES
for fp in SEL:
    rng=np.random.default_rng(7+fp); ha=hb=0; t=time.time()
    n=max(6,int(round(fp*1.3)))   # chip width ~1.3 x face width; GT face box = central fp x fp
    for chip in chips:
        bw,bh=fp*3.2,fp*11.3                        # person box implied by face size
        side=int(max(bw,bh*0.38)*1.35)               # head ROI side used by test_12
        cx=rng.uniform(side,W-side); cy=rng.uniform(side*1.2,Hh-side)
        sc=bg(rng,W,Hh)[:,:,:] if False else bg(rng,W,Hh)
        paste(sc,chip,cx,cy,n); gt=(cx-fp/2,cy-fp/2,cx+fp/2,cy+fp/2)
        # A: test_11 style, whole frame stretched to 640x640
        sa=cv2.resize(sc,(640,640),interpolation=cv2.INTER_AREA); k=(640/W,640/Hh)
        da=detect(sa); ga=(gt[0]*k[0],gt[1]*k[1],gt[2]*k[0],gt[3]*k[1])
        ha+=any(iou(d,ga)>=0.3 for d in da)
        # B: test_12 style, head ROI (centre = person-box head centre, with +-0.3 face jitter) upscaled to 640
        rcx=cx+rng.uniform(-.3,.3)*fp; rcy=cy+1.52*fp+rng.uniform(-.3,.3)*fp
        x1=int(np.clip(rcx-side/2,0,W-side)); y1=int(np.clip(rcy-side/2,0,Hh-side))
        roi=sc[y1:y1+side,x1:x1+side]; sb=cv2.resize(roi,(640,640),interpolation=cv2.INTER_CUBIC); s=640/side
        db=detect(sb); gb=((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s)
        hb+=any(iou(d,gb)>=0.3 for d in db)
    R[str(fp)]={"whole_frame_640":ha/len(chips),"head_roi_upscaled":hb/len(chips)}; print(fp,R[str(fp)],round(time.time()-t),flush=True)
    json.dump(R,open("sim_det.json","w"),indent=1)
print("DONE",flush=True)
