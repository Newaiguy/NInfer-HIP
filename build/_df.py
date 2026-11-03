import os,hashlib
A=r"D:\ninfer-hip-migrate\ninfer\src"
B=r"D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r6\src\infer\src"
def h(p):
    return hashlib.sha256(open(p,'rb').read()).hexdigest()
diff=[];only=[]
for root,_,fs in os.walk(A):
    for f in fs:
        if f.endswith(('.obj','.o')): continue
        pa=os.path.join(root,f); rel=os.path.relpath(pa,A); pb=os.path.join(B,rel)
        if not os.path.exists(pb): only.append("NEW "+rel); continue
        if h(pa)!=h(pb): diff.append(rel)
print("DIFF",len(diff)); [print(" ",d) for d in diff[:12]]
print("ONLY",len(only)); [print(" ",o) for o in only[:6]]