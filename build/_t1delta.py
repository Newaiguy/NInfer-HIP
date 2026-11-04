
import json,re
rows=json.load(open(r"D:\ninfer-hip-migrate\build\_symdelta.json"))
pat=re.compile(r"vec6kernelIL9ggml_type(\d+)ELi(\d+)ELb(\d)ELi(\d+)E")
sel=[]
for idx,n,a,b in rows:
    m=pat.search(n)
    if m:
        t,T,F,K=[int(x) for x in m.groups()]
        if T==1: sel.append((idx,t,F,K,a,b))
sel.sort(key=lambda r:-(r[5]-r[4]))
print("T=1 delta rows:",len(sel))
for idx,t,F,K,a,b in sel[:40]:
    print("obj%-4d type%-3d F%d K%-6d %6d -> %6d  (%+d)"%(idx,t,F,K,a,b,b-a))
print("... total growth:",sum(r[5]-r[4] for r in sel))
