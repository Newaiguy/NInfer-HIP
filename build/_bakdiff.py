
import os, hashlib, difflib
root=r"D:\ninfer-hip-migrate\ninfer\src"
def h(p):
    return hashlib.sha1(open(p,"rb").read()).hexdigest()[:12]
rows=[]
for dp,dn,fn in os.walk(root):
    for f in fn:
        if ".bak" not in f: continue
        # candidate original name = strip .bak... suffix
        i=f.find(".bak")
        orig=os.path.join(dp,f[:i])
        p=os.path.join(dp,f)
        if not os.path.exists(orig):
            rows.append((os.path.relpath(p,root),"?missing-orig")); continue
        hp,ho=h(p),h(orig)
        if hp==ho:
            rows.append((os.path.relpath(p,root),"IDENTICAL")); continue
        a=open(orig,encoding="utf-8",errors="replace").read().splitlines()
        b=open(p,encoding="utf-8",errors="replace").read().splitlines()
        d=list(difflib.unified_diff(a,b,lineterm=""))
        add=sum(1 for x in d if x.startswith("+") and not x.startswith("+++"))
        rem=sum(1 for x in d if x.startswith("-") and not x.startswith("---"))
        rows.append((os.path.relpath(p,root),"diff +%d -%d"%(add,rem)))
for r,s in rows: print("%-78s %s"%(r,s))
