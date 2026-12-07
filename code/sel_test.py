import sys, json, glob, time, cv2, numpy as np
sys.argv=[sys.argv[0]]  # avoid sim_det2 CLI loop (no sizes -> loop does nothing)
import sim_det2 as D
W,Hh=D.W,D.Hh; chips=D.chips
res={}
for fp in (12,16,20,26,36,48):
    rng=np.random.default_rng(900+fp); n=max(6,int(round(fp*1.3))); ok={"conf_x_width":0,"max_conf":0,"center_penalty":0}; found=0
    bh=fp*11.3; side=int(max(fp*3.2,bh*.38)*1.35)
    for ci,chip in enumerate(chips):
        cx=rng.uniform(side*1.5,W-side*1.5); cy=rng.uniform(side*1.2,Hh-side*1.2)
        sc=D.bg(rng); D.paste(sc,chip,cx,cy,n); gt=(cx-fp/2,cy-fp/2,cx+fp/2,cy+fp/2)
        sg=rng.choice([-1,1]); D.paste(sc,chips[(ci+7)%100],cx+sg*rng.uniform(2.5,4.0)*fp,cy+rng.uniform(-.3,.3)*fp,n)
        x1,y1,sd=D.roi_for(fp,cx,cy,rng,.3); d,s=D.run_roi(sc,x1,y1,sd)
        gb=((gt[0]-x1)*s,(gt[1]-y1)*s,(gt[2]-x1)*s,(gt[3]-y1)*s)
        c=[x for x in d if x[4]>=.3]
        if not c: continue
        found+=any(D.iou(x[:4],gb)>=.3 for x in c)
        def good(x): return D.iou(x[:4],gb)>=.3
        ok["conf_x_width"]+=good(max(c,key=lambda x:x[4]*(x[2]-x[0])))
        ok["max_conf"]+=good(max(c,key=lambda x:x[4]))
        def pen(x):
            w=x[2]-x[0]; dx=((x[0]+x[2])/2-320); return x[4]*np.exp(-0.5*(dx/(1.2*w))**2)
        ok["center_penalty"]+=good(max(c,key=pen))
    res[fp]=dict(found=found/100,**{k:v/100 for k,v in ok.items()}); print(fp,res[fp],flush=True)
json.dump(res,open("res2_sel.json","w"),indent=1)
