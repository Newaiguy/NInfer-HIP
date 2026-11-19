import os,hashlib
rel=r"src\infer\src\ops\softmax_attention\dense\causal_cache\decode_t1_simt.cuh"
print("CUR", hashlib.sha256(open(r"D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_simt.cuh","rb").read()).hexdigest()[:10])
for v in ["pre-r4","pre-r5","pre-r6","pre-r7"]:
    p=os.path.join(r"D:\ninfer-hip-migrate\releases",f"infer-hip-0.1.0-{v}",rel)
    print(v, hashlib.sha256(open(p,"rb").read()).hexdigest()[:10] if os.path.exists(p) else "MISSING")