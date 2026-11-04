import os, hashlib, difflib
r5=r"D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r5\src\infer"
cur=r"D:\ninfer-hip-migrate\ninfer\src"
files=["core/arena.cu","models/qwen3_5/program/planning/startup.cpp"]
for f in files:
    a=os.path.join(r5,f); b=os.path.join(cur,f)
    print(f,"r5",os.path.exists(a),"cur",os.path.exists(b))
    if os.path.exists(a) and os.path.exists(b):
        ta=open(a,encoding="utf-8",errors="replace").read().splitlines()
        tb=open(b,encoding="utf-8",errors="replace").read().splitlines()
        d=list(difflib.unified_diff(ta,tb,"r5","cur",lineterm="",n=1))
        print("diff lines",len(d))
        print("\n".join(d[:60]))
