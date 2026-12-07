import os,json,glob,numpy as np,torch,torch.nn as nn,cv2,sys
sys.argv=['x']
src=open('/kaggle/working/t.py').read().split("dev=\"cuda\"")[0]
src=src.split("tr=pd.read_csv")[0]+"\n"+src.split("va[\"y\"]=(va.gender==\"Male\").astype(int)")[1]
exec(src)
import pandas as pd
fs=sorted(glob.glob('/kaggle/input/datasets/jangedoo/utkface-new/UTKFace/*.jpg'))
rows=[]
for f in fs:
    p=os.path.basename(f).split('_')
    if len(p)>=4 and p[1] in('0','1'): rows.append((f,int(p[1]==('0')),int(p[0])))
df=pd.DataFrame(rows,columns=['file','y','age']).sample(frac=1,random_state=1).iloc[:6000].reset_index(drop=True)
R=''
class U(torch.utils.data.Dataset):
    def __init__(s,fixed): s.fixed=fixed
    def __len__(s): return len(df)
    def __getitem__(s,i):
        img=cv2.imread(df.file[i]); rng=np.random.default_rng(i+s.fixed*100003)
        if s.fixed>0: img=degrade(img,s.fixed,rng)
        return prep(img),int(df.y[i])
def load(p):
    m=torchvision.models.efficientnet_b3(weights=None); m.classifier[1]=nn.Linear(1536,2); m.load_state_dict(torch.load(p,map_location='cpu')); return m.cuda().eval()
A=load(CK); B=load('/kaggle/working/gender_scale_ep1.pt')
res={}
for s in [0,8,10,12,16,20,26,36,48]:
    ca=[];cb=[]
    for x,y in torch.utils.data.DataLoader(U(s),batch_size=128,num_workers=4):
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
            pa=A(x.cuda()).argmax(1).cpu(); pb=B(x.cuda()).argmax(1).cpu()
        ca+=(pa==y).tolist(); cb+=(pb==y).tolist()
    ca=np.array(ca,float); cb=np.array(cb,float); d=cb-ca
    rng=np.random.default_rng(0); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(1000)]
    res[s]=dict(base=round(ca.mean(),4),scale=round(cb.mean(),4),diff=round(d.mean(),4),lo=round(float(np.percentile(bs,2.5)),4),hi=round(float(np.percentile(bs,97.5)),4),n=len(d))
    print('UTK',s,json.dumps(res[s]),flush=True)
json.dump(res,open('/kaggle/working/res_utk.json','w')); print('UTKDONE')
