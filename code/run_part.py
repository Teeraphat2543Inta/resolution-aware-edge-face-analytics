import sys, json, os, time, glob, cv2, numpy as np
import sim_demo as S
task=sys.argv[1]; sizes=[int(x) for x in sys.argv[2:]]; f=f"res_{task}.json"
R=json.load(open(f)) if os.path.exists(f) else {}
H=S.H
if task=="gender":
    fs=sorted(glob.glob(H+"test_gender_diverse/*.jpg")); imgs=[(cv2.imread(p),1 if os.path.basename(p).startswith("Male") else 0) for p in fs]
    if "baseline_full" not in R:
        R["baseline_full"]=float(np.mean([(S.pmale(i)>.5)==bool(y) for i,y in imgs])); R["n"]=len(imgs)
    for fp in sizes:
        rng=np.random.default_rng(fp); single=[]; vote=[]
        for im,y in imgs:
            ps=[S.pmale(S.degrade(im,fp,rng)) for _ in range(5)]
            single+=[(p>.5)==bool(y) for p in ps]; vote.append((np.mean(ps)>.5)==bool(y))
        R[str(fp)]={"single":float(np.mean(single)),"vote":float(np.mean(vote))}; print(task,fp,R[str(fp)],flush=True)
else:
    folder,K,step={"age_children":("test_children",5,1),"age_all":("test_all_ages",3,5)}[task]
    fs=sorted(glob.glob(H+folder+"/*.jpg"))[::step]; data=[(cv2.imread(p),float(os.path.basename(p).split("_")[0])) for p in fs]
    if "baseline_full_mae" not in R:
        R["baseline_full_mae"]=float(np.mean([abs(S.age(i)-y) for i,y in data])); R["n"]=len(data)
    for fp in sizes:
        rng=np.random.default_rng(100+fp); se=[]; ve=[]
        for im,y in data:
            ps=[S.age(S.degrade(im,fp,rng)) for _ in range(K)]
            se+=[abs(p-y) for p in ps]; ve.append(abs(np.mean(ps)-y))
        R[str(fp)]={"single_mae":float(np.mean(se)),"vote_mae":float(np.mean(ve))}; print(task,fp,R[str(fp)],flush=True)
json.dump(R,open(f,"w"),indent=1)
