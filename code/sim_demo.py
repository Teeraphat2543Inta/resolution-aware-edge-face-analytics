#!/usr/bin/env python3
"""Float-model (CPU/ONNX) simulation of gender/age accuracy vs face size in pixels.
NOT a board measurement: no INT8 quantization, no hobot_dnn, synthetic degradation only."""
import os, sys, json, glob, time, cv2, numpy as np, onnxruntime as ort
H=os.path.expanduser("~/mnt/"); SIZES=[8,10,12,16,18,20,26,30,36,48,72,100]
MEAN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)
def sess(f):
    se=ort.SessionOptions(); se.intra_op_num_threads=4; se.log_severity_level=3
    return ort.InferenceSession(H+"gender_v5/"+f,se,providers=["CPUExecutionProvider"])
G=sess("gender_v9_clean_simplified.onnx"); A=sess("age_effb3_v2_raw_simplified.onnx")
def prep(bgr,s):
    h,w=bgr.shape[:2]; it=cv2.INTER_AREA if max(h,w)>s else cv2.INTER_CUBIC
    r=cv2.cvtColor(cv2.resize(bgr,(s,s),interpolation=it),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return np.ascontiguousarray(((r-MEAN)/STD).transpose(2,0,1)[None])
def pmale(bgr):
    l=G.run(None,{"input" if G.get_inputs()[0].name=="input" else G.get_inputs()[0].name:prep(bgr,224)})[0][0]
    e=np.exp(l-l.max()); return float((e/e.sum())[1])
def age(bgr): return float(A.run(None,{A.get_inputs()[0].name:prep(bgr,300)})[0].flatten()[0])
def degrade(img,face_px,rng):
    n=max(6,int(round(face_px*1.3))); h,w=img.shape[:2]
    dx,dy=rng.uniform(-.5,.5,2)*w/n
    M=np.float32([[1,0,dx],[0,1,dy]]); sh=cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
    s=cv2.resize(sh,(n,n),interpolation=cv2.INTER_AREA).astype(np.float32)
    s=np.clip(s+rng.normal(0,3,s.shape),0,255).astype(np.uint8)
    ok,b=cv2.imencode(".jpg",s,[cv2.IMWRITE_JPEG_QUALITY,85]); return cv2.imdecode(b,1)
def run_gender(K):
    fs=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); out={}
    imgs=[(cv2.imread(f),1 if os.path.basename(f).startswith("Male") else 0) for f in fs]
    base=np.mean([(pmale(i)>.5)==bool(y) for i,y in imgs]); out["baseline_full"]=float(base); out["n"]=len(imgs)
    for fp in SIZES:
        rng=np.random.default_rng(fp); single=[]; vote=[]
        for im,y in imgs:
            ps=[pmale(degrade(im,fp,rng)) for _ in range(K)]
            single+= [(p>.5)==bool(y) for p in ps]; vote.append((np.mean(ps)>.5)==bool(y))
        out[fp]={"single":float(np.mean(single)),"vote":float(np.mean(vote))}; print("gender",fp,out[fp],flush=True)
    return out
def run_age(folder,K,step,name):
    fs=sorted(glob.glob(H+folder+"/*.jpg"))[::step]; data=[(cv2.imread(f),float(os.path.basename(f).split("_")[0])) for f in fs]
    out={"n":len(data),"baseline_full_mae":float(np.mean([abs(age(i)-y) for i,y in data]))}
    for fp in SIZES:
        rng=np.random.default_rng(100+fp); se=[]; ve=[]
        for im,y in data:
            ps=[age(degrade(im,fp,rng)) for _ in range(K)]
            se+=[abs(p-y) for p in ps]; ve.append(abs(np.mean(ps)-y))
        out[fp]={"single_mae":float(np.mean(se)),"vote_mae":float(np.mean(ve))}; print(name,fp,out[fp],flush=True)
    return out
if __name__=="__main__":
    t=time.time(); R={"sizes":SIZES}
    R["gender"]=run_gender(5); json.dump(R,open("sim_cls.json","w"),indent=1)
    R["age_children"]=run_age("test_children",5,1,"children"); json.dump(R,open("sim_cls.json","w"),indent=1)
    R["age_all"]=run_age("test_all_ages",3,5,"all"); json.dump(R,open("sim_cls.json","w"),indent=1)
    print("DONE",time.time()-t,flush=True)
