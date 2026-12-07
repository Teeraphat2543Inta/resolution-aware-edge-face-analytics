#!/usr/bin/env python3
"""Baselines for the detection stage: (A) whole frame->640, (B) full-frame tiling at native scale (8 tiles of 640, 25 % overlap),
(C) head ROI at native scale (no upscaling), (D) head ROI upscaled to 640 (proposed). Float TFLite, synthetic scenes. Usage: sim_det3.py SIZE..."""
import sys, json, os, time, cv2, numpy as np
args=sys.argv[1:]; sys.argv=[sys.argv[0]]
import sim_det2 as D
W,Hh=D.W,D.Hh; chips=D.chips; out="res3_det.json"; R=json.load(open(out)) if os.path.exists(out) else {}
xs=[0,480,960,1280]; ys=[0,440]
def hit(dets,gt,thr=.3): return any(d[4]>=thr and D.iou(d[:4],gt)>=.3 for d in dets)
for fp in [int(a) for a in args]:
    t=time.time(); n=max(6,int(round(fp*1.3))); rng=np.random.default_rng(3000+fp); H={k:0 for k in "ABCD"}; FPc={k:0 for k in "ABCD"}
    bh=fp*11.3; side=int(max(fp*3.2,bh*.38)*1.35)
    for chip in chips:
        cx=rng.uniform(side*1.5,W-side*1.5); cy=rng.uniform(side*1.2,Hh-side*1.2)
        sc=D.bg(rng); D.paste(sc,chip,cx,cy,n); gt=(cx-fp/2,cy-fp/2,cx+fp/2,cy+fp/2)
        # A whole frame
        d=D.detect(cv2.resize(sc,(640,640),interpolation=cv2.INTER_AREA)); k=(640/W,640/Hh)
        g=(gt[0]*k[0],gt[1]*k[1],gt[2]*k[0],gt[3]*k[1]); H["A"]+=hit(d,g)
        # B tiling at native scale
        okB=False
        for y0 in ys:
            for x0 in xs:
                tile=sc[y0:y0+640,x0:x0+640]
                if tile.shape[0]<640: tile=cv2.copyMakeBorder(tile,0,640-tile.shape[0],0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
                d=D.detect(tile); okB|=hit(d,(gt[0]-x0,gt[1]-y0,gt[2]-x0,gt[3]-y0))
        H["B"]+=okB
        # C/D head ROI (error +-0.3 face)
        x1,y1,sd=D.roi_for(fp,cx,cy,rng,.3); roi=sc[y1:y1+sd,x1:x1+sd]
        canvas=np.full((640,640,3),114,np.uint8); r2=cv2.resize(roi,(640,640),interpolation=cv2.INTER_AREA) if sd>640 else roi
        o=(640-r2.shape[0])//2; canvas[o:o+r2.shape[0],o:o+r2.shape[1]]=r2; s2=640/sd if sd>640 else 1.0
        d=D.detect(canvas); g=((gt[0]-x1)*s2+o,(gt[1]-y1)*s2+o,(gt[2]-x1)*s2+o,(gt[3]-y1)*s2+o); H["C"]+=hit(d,g)
        d,s=D.run_roi(sc,x1,y1,sd); H["D"]+=hit(d,((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s))
    R[str(fp)]={k:v/len(chips) for k,v in H.items()}; R[str(fp)]["roi_side"]=side; json.dump(R,open(out,"w")); print(fp,R[str(fp)],round(time.time()-t),"s",flush=True)
