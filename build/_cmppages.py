import glob,hashlib,os
for name in ["kpages","vpages","kscale","vscale","k","v","tables","pos"]:
    hs=[]
    for d in ["build/kvd1","build/kvd2"]:
        p=os.path.join(d,name+"_0.bin")
        if not os.path.exists(p):
            hs.append("MISSING"); continue
        b=open(p,"rb").read()
        hs.append(hashlib.sha256(b).hexdigest()[:16]+" %d"%len(b))
    same = hs[0]==hs[1]
    print(f"{name:8s} {'SAME' if same else 'DIFF'}  {hs[0]}  |  {hs[1]}")
