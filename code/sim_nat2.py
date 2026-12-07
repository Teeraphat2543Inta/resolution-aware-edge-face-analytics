import numpy as np, cv2, json, detlib as D
from skimage import data
import numpy as np
def raw(bgr640):
    x=cv2.cvtColor(bgr640,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    D.it.set_tensor(D.ii,np.ascontiguousarray(x.transpose(2,0,1)[None])); D.it.invoke(); return D.it.get_tensor(D.oi)[0][4].max()
names=["coffee","chelsea","rocket","coins","page","brick","grass","gravel","moon","text","cat","horse","clock","colorwheel"]
rng=np.random.default_rng(5); FPm=[]; 
for n in names:
    a=getattr(data,n)(); a=a if a.ndim==3 else np.stack([a]*3,-1); im=cv2.cvtColor(np.ascontiguousarray(a[...,:3].astype(np.uint8)),cv2.COLOR_RGB2BGR); h,w=im.shape[:2]
    for _ in range(40):
        s=int(rng.uniform(30,min(400,h,w))); x=int(rng.integers(0,w-s+1)); y=int(rng.integers(0,h-s+1)); FPm.append((n,raw(cv2.resize(im[y:y+s,x:x+s],(640,640),interpolation=cv2.INTER_CUBIC))))
mx=np.array([m for _,m in FPm]); nn=[n for n,_ in FPm]
# true-face max score distribution at 12/16/26 px
chips=D.chips[:60]; rec={}
for fpx in [12,16,26]:
    sc=[]
    for i,chip in enumerate(chips):
        im=cv2.resize(data.coffee()[...,:3][:, :, ::-1].copy(),(1920,1080)); side=int(max(fpx*3.2,fpx*11.3*.38)*1.35); cx=rng.uniform(side,1920-side); cy=rng.uniform(side*1.2,1080-side)
        D.paste(im,chip,cx,cy,max(6,int(round(fpx*1.3)))); x1=int(np.clip(cx-side/2,0,1920-side)); y1=int(np.clip(cy+1.52*fpx-side/2,0,1080-side))
        sc.append(raw(cv2.resize(im[y1:y1+side,x1:x1+side],(640,640),interpolation=cv2.INTER_CUBIC)))
    rec[fpx]=np.array(sc)
R={}
for t in [0.3,0.4,0.5,0.6,0.7]:
    R[t]=dict(fp_rate=float((mx>=t).mean()),fp_cat_text=float((mx[[n in("cat","chelsea","text") for n in nn]]>=t).mean()),fp_other=float((mx[[n not in("cat","chelsea","text") for n in nn]]>=t).mean()),**{f"recall_{k}":float((v>=t).mean()) for k,v in rec.items()})
    print(t,{k:round(v,3) for k,v in R[t].items()})
json.dump(R,open("resE_conf.json","w"))
