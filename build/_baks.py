
import os, time
root=r"D:\ninfer-hip-migrate\ninfer\src"
baks=[]
for dp,dn,fn in os.walk(root):
    for f in fn:
        if ".bak" in f or f.endswith(".orig") or ".old" in f:
            p=os.path.join(dp,f)
            baks.append((os.path.relpath(p,root), os.path.getsize(p), time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))))
baks.sort()
print(len(baks),"backup files")
for r,s,t in baks: print("%-72s %9d %s"%(r,s,t))
