
import os, shutil, hashlib
root=r"D:\ninfer-hip-migrate"
rel=os.path.join(root,"releases")
want=["ggml_bridge_vec.cuh","ggml_bridge.h","recurrent.cuh"]
found={}
for dp,dn,fn in os.walk(rel):
    for f in fn:
        if f in want and "pre-r6" in dp and dp.endswith("infer\\src\\ops\\linear\\gguf") or (f=="recurrent.cuh" and "pre-r6" in dp and dp.endswith("gated_delta_net")):
            found.setdefault(f,[]).append(os.path.join(dp,f))
for k,v in found.items():
    for p in v: print(k,"->",p, os.path.getsize(p))
# stage copies
stage=os.path.join(root,"build","_r6stage"); os.makedirs(stage,exist_ok=True)
for k,v in found.items():
    if v:
        shutil.copyfile(v[0], os.path.join(stage,k))
        print("staged",k,hashlib.sha1(open(v[0],"rb").read()).hexdigest()[:10])
