import os,glob,hashlib
gz=r"D:\ninfer-hip-migrate\build\_gz"
cur=r"D:\ninfer-hip-migrate\build_nordc"
def text_hash(p):
    b=open(p,"rb").read()
    return hashlib.sha256(b).hexdigest()[:16]
diff=[];same=[]
for a in sorted(glob.glob(os.path.join(gz,"*"))):
    n=os.path.basename(a); b=os.path.join(cur,n)
    if not os.path.exists(b): continue
    if os.path.getsize(a)==os.path.getsize(b):
        ha=text_hash(a); hb=text_hash(b)
        (same if ha==hb else diff).append((n,os.path.getsize(a),"size-same-content-diff"))
    else:
        diff.append((n,os.path.getsize(a),"size %d -> %d"%(os.path.getsize(a),os.path.getsize(b))))
print("identical=%d  differ=%d"%(len(same),len(diff)))
for n,s,d in diff: print("%-62s %9d  %s"%(n,s,d))
