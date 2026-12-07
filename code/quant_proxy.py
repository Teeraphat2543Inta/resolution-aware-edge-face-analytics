#!/usr/bin/env python3
"""INT8 PTQ *proxy* with ONNX Runtime static QDQ quantization (NOT the Horizon toolchain): does calibrating on small faces help?
Usage: python3 quant_proxy.py build NAME   |   python3 quant_proxy.py eval NAME SIZE..."""
import sys, os, glob, json, time, cv2, numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
import sim_demo as S, sim2
H=os.path.expanduser("~/mnt/gender_v5/"); SRC="gender_src13.onnx"
cal=[np.fromfile(f,dtype=np.uint8).reshape(224,224,3) for f in sorted(glob.glob(H+"cal100/*.bin"))]
def norm(rgb): return np.ascontiguousarray(((rgb.astype(np.float32)/255.-S.MEAN)/S.STD).transpose(2,0,1)[None])
def cal_set(kind):
    rng=np.random.default_rng(5); out=[]
    for rgb in cal:
        if kind=="full": out.append(norm(rgb))
        else:
            fp=int(rng.choice([12,16,20,26,36,48,72])); bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); d=sim2.degrade2(bgr,fp,rng)
            out.append(S.prep(d,224))
    return out
class R(CalibrationDataReader):
    def __init__(s,data): s.it=iter([{"input":d} for d in data])
    def get_next(s): return next(s.it,None)
CFG={"mm_low":("low",CalibrationMethod.MinMax),"mm_full":("full",CalibrationMethod.MinMax),"pct_full":("full",CalibrationMethod.Percentile),"pct_low":("low",CalibrationMethod.Percentile)}
if sys.argv[1]=="build":
    name=sys.argv[2]; kind,meth=CFG[name]; t=time.time()
    kw=dict(extra_options={"CalibPercentile":99.995}) if meth==CalibrationMethod.Percentile else {}
    quantize_static(SRC,f"q_{name}.onnx",R(cal_set(kind)),quant_format=QuantFormat.QDQ,per_channel=True,weight_type=QuantType.QInt8,activation_type=QuantType.QInt8,calibrate_method=meth,**kw)
    print("built",name,round(time.time()-t),"s",os.path.getsize(f"q_{name}.onnx")//1024,"KB")
else:
    name=sys.argv[2]; sizes=[int(x) for x in sys.argv[3:]]
    M=sim2.meta_utk(); imgs=[cv2.imread(m["f"]) for m in M]; y=np.array([m["male"] for m in M])
    se=ort.SessionOptions(); se.intra_op_num_threads=4; se.log_severity_level=3
    sess=ort.InferenceSession("gender_src.onnx" if name=="float" else f"q_{name}.onnx",se,providers=["CPUExecutionProvider"]); inp=sess.get_inputs()[0].name
    f="res4_quant.json"; Rr=json.load(open(f)) if os.path.exists(f) else {}
    for fp in sizes:
        rng=np.random.default_rng(9000+fp); P=[]; t=time.time()
        for im in imgs:
            x=S.prep(im,224) if fp==0 else S.prep(sim2.degrade2(im,fp,rng),224)
            l=sess.run(None,{inp:x})[0][0]; e=np.exp(l-l.max()); P.append(float((e/e.sum())[1]))
        Rr.setdefault(name,{})[str(fp)]=P; Rr["y"]=y.tolist(); json.dump(Rr,open(f,"w"))
        print(name,fp,round(float(((np.array(P)>.5)==(y==1)).mean()),3),round(time.time()-t),"s",flush=True)
