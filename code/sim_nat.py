import sys; sys.argv=[sys.argv[0]]
import numpy as np, cv2, json, time, glob
from skimage import data
import detlib as D
names=["coffee","chelsea","rocket","coins","page","brick","grass","gravel","moon","text","cat","horse","clock","colorwheel"]
imgs={}
for n in names:
    try:
        a=getattr(data,n)(); a=a if a.ndim==3 else np.stack([a]*3,-1); a=a[...,:3]
        imgs[n]=cv2.cvtColor(np.ascontiguousarray(a.astype(np.uint8)),cv2.COLOR_RGB2BGR)
    except Exception as e: print("skip",n,e)
print(list(imgs),flush=True)
rng=np.random.default_rng(5); R={}
# 1) false positives: random square crops (30..400 px native, upscaled to 640) from face-free natural images
t=time.time(); fp=0; n=0; per={}
for name,im in imgs.items():
    h,w=im.shape[:2]; c=0; m=0
    for _ in range(40):
        s=int(rng.uniform(30,min(400,h,w))); x=int(rng.integers(0,w-s+1)); y=int(rng.integers(0,h-s+1))
        roi=cv2.resize(im[y:y+s,x:x+s],(640,640),interpolation=cv2.INTER_CUBIC); d=D.detect(roi,0.3); m+=1; c+=len(d)>0
    per[name]=(c,m); fp+=c; n+=m
R["fp"]=dict(crops=n,with_detection=fp,rate=fp/n,per=per); print("FP",fp,n,round(fp/n,3),per,round(time.time()-t),flush=True)
# 2) recall: paste face chips (12/16/26 px) on natural backgrounds, head-ROI upscaled, side as test_12
chips=D.chips[:60]; R["recall"]={}
for fpx in [12,16,26]:
    hit=0; nfa=0; tot=0
    for i,chip in enumerate(chips):
        im=list(imgs.values())[i%len(imgs)]; im=cv2.resize(im,(1920,1080),interpolation=cv2.INTER_CUBIC); sc=im.copy()
        side=int(max(fpx*3.2,fpx*11.3*0.38)*1.35); cx=rng.uniform(side,1920-side); cy=rng.uniform(side*1.2,1080-side)
        D.paste(sc,chip,cx,cy,max(6,int(round(fpx*1.3)))); gt=(cx-fpx/2,cy-fpx/2,cx+fpx/2,cy+fpx/2)
        x1=int(np.clip(cx-side/2,0,1920-side)); y1=int(np.clip(cy+1.52*fpx-side/2,0,1080-side)); roi=cv2.resize(sc[y1:y1+side,x1:x1+side],(640,640),interpolation=cv2.INTER_CUBIC); s=640/side
        ds=D.detect(roi,0.3); g=((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s)
        ok=any(D.iou(d,g)>=0.3 for d in ds); hit+=ok; nfa+=sum(1 for d in ds if D.iou(d,g)<0.3); tot+=1
    R["recall"][fpx]=dict(recall=hit/tot,extra_boxes_per_roi=nfa/tot,n=tot); print(fpx,R["recall"][fpx],flush=True)
json.dump(R,open("resE_natural.json","w"),indent=1)
