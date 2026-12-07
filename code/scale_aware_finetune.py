import os,time,json,math,numpy as np,pandas as pd,cv2,torch,torch.nn as nn,torchvision
cv2.setNumThreads(1)
R="/kaggle/input/datasets/ghaidaalatoum/fairface/fairface/"; CK="/kaggle/input/datasets/teeraphatinta/gender/gender_v8_ep8.pt"
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
EPOCHS=int(os.environ.get("EP","2")); BS=96; SIZES=[8,10,12,16,20,26,36,48,72]
tr=pd.read_csv(R+"fairface_label_train.csv"); va=pd.read_csv(R+"fairface_label_val.csv")
tr["y"]=(tr.gender=="Male").astype(int); va["y"]=(va.gender=="Male").astype(int)
def degrade(img,fp,rng,sig=3,q=85):
    n=max(6,int(round(fp*1.3))); h,w=img.shape[:2]
    sc=rng.uniform(.92,1.08); rot=rng.uniform(-5,5); dx,dy=rng.uniform(-.06,.06,2)*w
    M=cv2.getRotationMatrix2D((w/2,h/2),rot,1/sc); M[:,2]+=(dx,dy)
    sh=cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
    s=cv2.resize(sh,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)
    if sig: s=np.clip(s+rng.normal(0,sig,s.shape),0,255)
    s=s.astype(np.uint8)
    if q:
        ok,b=cv2.imencode(".jpg",s,[cv2.IMWRITE_JPEG_QUALITY,q]); s=cv2.imdecode(b,1)
    return s
def prep(bgr):
    h,w=bgr.shape[:2]; it=cv2.INTER_AREA if max(h,w)>224 else cv2.INTER_CUBIC
    r=cv2.cvtColor(cv2.resize(bgr,(224,224),interpolation=it),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return torch.from_numpy(np.ascontiguousarray(((r-MEAN)/STD).transpose(2,0,1)))
class DS(torch.utils.data.Dataset):
    def __init__(s,df,mode,fixed=None): s.f=df.file.values; s.y=df.y.values; s.mode=mode; s.fixed=fixed
    def __len__(s): return len(s.f)
    def __getitem__(s,i):
        img=cv2.imread(R+s.f[i]); rng=np.random.default_rng((i*7919+int(time.time()*1000))%(2**32) if s.mode=="train" else i+s.fixed*100003)
        if s.mode=="train":
            if rng.random()<0.5: fp=float(np.exp(rng.uniform(np.log(8),np.log(72)))); img=degrade(img,fp,rng); 
            elif rng.random()<0.3: pass
            if rng.random()<0.5 and s.mode=="train": img=img[:,::-1].copy()
        elif s.fixed>0: img=degrade(img,s.fixed,rng)
        return prep(img),int(s.y[i])
def model():
    m=torchvision.models.efficientnet_b3(weights=None); m.classifier[1]=nn.Linear(1536,2); m.load_state_dict(torch.load(CK,map_location="cpu")); return m
dev="cuda"; net=model().to(dev); net=nn.DataParallel(net)
@torch.no_grad()
def evaluate(net,df,fixed,n=None):
    net.eval(); d=df if n is None else df.sample(n,random_state=0)
    dl=torch.utils.data.DataLoader(DS(d,"val",fixed),batch_size=128,num_workers=4); c=t=0; tp=tn=np_=nn_=0
    for x,y in dl:
        with torch.autocast("cuda",dtype=torch.float16): o=net(x.to(dev))
        p=o.argmax(1).cpu(); c+=int((p==y).sum()); t+=len(y)
        tp+=int(((p==1)&(y==1)).sum()); np_+=int((y==1).sum()); tn+=int(((p==0)&(y==0)).sum()); nn_+=int((y==0).sum())
    return c/t,tp/np_,tn/nn_
def table(net,tag,n=None):
    out={}
    for s in [0]+SIZES:
        a,m,f=evaluate(net,va,s,n); out[s]=(round(a,4),round(m,4),round(f,4))
    print(tag,"acc/male-recall/female-recall by size:",json.dumps(out),flush=True); return out
res={"base":table(net,"BASE v8_ep8",3000)}
opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4); scaler=torch.amp.GradScaler()
dl=torch.utils.data.DataLoader(DS(tr,"train"),batch_size=BS,shuffle=True,num_workers=4,drop_last=True,persistent_workers=True)
steps=EPOCHS*len(dl); sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,total_steps=steps,pct_start=0.1); crit=nn.CrossEntropyLoss(label_smoothing=0.05)
t0=time.time(); it=0
for ep in range(EPOCHS):
    net.train()
    for x,y in dl:
        with torch.autocast("cuda",dtype=torch.float16): loss=crit(net(x.to(dev)),y.to(dev))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); it+=1
        if it%100==0: print(ep,it,steps,round(loss.item(),4),round(time.time()-t0),flush=True)
    torch.save(net.module.state_dict(),f"/kaggle/working/gender_scale_ep{ep}.pt"); res[f"ep{ep}"]=table(net,f"EP{ep}",3000)
res["final_full_val"]=table(net,"FINAL full val")
json.dump({k:{str(s):v for s,v in d.items()} for k,d in res.items()},open("/kaggle/working/res_scale_train.json","w"))
print("DONE",round(time.time()-t0))
