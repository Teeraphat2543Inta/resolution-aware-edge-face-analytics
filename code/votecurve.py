import sys, os, numpy as np, cv2, onnxruntime as ort, json, sim2, sim_demo as S
fp=int(sys.argv[1]); K=10; out=f"vote_{fp}.npy"
se=ort.SessionOptions(); se.intra_op_num_threads=4; se.log_severity_level=3
sess=ort.InferenceSession("gender_src13.onnx",se,providers=["CPUExecutionProvider"]); inp=sess.get_inputs()[0].name
M=sim2.meta_utk(); rng=np.random.default_rng(777+fp); Z=np.zeros((len(M),K),np.float32)
def prep(bgr):
    r=cv2.cvtColor(cv2.resize(bgr,(224,224),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return np.ascontiguousarray(((r-S.MEAN)/S.STD).transpose(2,0,1)[None])
for i,m in enumerate(M):
    im=cv2.imread(m["f"])
    for k in range(K):
        o=sess.run(None,{inp:prep(sim2.degrade2(im,fp,rng))})[0][0]; Z[i,k]=o[1]-o[0]
np.save(out,Z); print(fp,"done",flush=True)
