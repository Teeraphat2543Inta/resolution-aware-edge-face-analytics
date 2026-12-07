#!/usr/bin/env python3
"""Penultimate-feature extraction (1536-d, after global average pooling) for head-only adaptation experiments.
Usage: python3 sim5.py gender|age SIZE...   -> feats_<task>_<size>.npy (float16, N x K x 1536). size 0 = full size (K=1)."""
import sys, os, glob, cv2, numpy as np, onnx, onnxruntime as ort
import sim_demo as S, sim2
task=sys.argv[1]; sizes=[int(x) for x in sys.argv[2:]]; H=S.H
src="gender_src13.onnx" if task=="gender" else H+"gender_v5/age_effb3_v2_raw_simplified.onnx"; size_in=224 if task=="gender" else 300
ext=f"feat_{task}.onnx"
if not os.path.exists(ext):
    m=onnx.load(src); m.graph.output.append(onnx.helper.make_tensor_value_info("/Flatten_output_0",onnx.TensorProto.FLOAT,[1,1536])); onnx.save(m,ext)
se=ort.SessionOptions(); se.intra_op_num_threads=4; se.log_severity_level=3
sess=ort.InferenceSession(ext,se,providers=["CPUExecutionProvider"]); inp=sess.get_inputs()[0].name
M=sim2.meta_utk(); items=[(m["f"],) for m in M]
if task=="gender": items=[(f,) for f in sorted(glob.glob(H+"test_gender_diverse/*.jpg"))]+items
imgs=[cv2.imread(i[0]) for i in items]
def prep(bgr):
    h,w=bgr.shape[:2]; it=cv2.INTER_AREA if max(h,w)>size_in else cv2.INTER_CUBIC
    r=cv2.cvtColor(cv2.resize(bgr,(size_in,size_in),interpolation=it),cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    return np.ascontiguousarray(((r-S.MEAN)/S.STD).transpose(2,0,1)[None])
for fp in sizes:
    out=f"feats_{task}_{fp}.npy"
    if os.path.exists(out): continue
    K=1 if fp==0 else 2; rng=np.random.default_rng(11000+fp); F=np.zeros((len(imgs),K,1536),np.float16); L=np.zeros((len(imgs),K),np.float32)
    for i,im in enumerate(imgs):
        for k in range(K):
            x=prep(im) if fp==0 else prep(sim2.degrade2(im,fp,rng)); r=sess.run(None,{inp:x}); L[i,k]=r[0].flatten()[-1] if task=="age" else r[0][0][1]-r[0][0][0]; F[i,k]=r[1].flatten()
    np.save(out,F); np.save(f"logit_{task}_{fp}.npy",L); print(task,fp,F.shape,flush=True)
