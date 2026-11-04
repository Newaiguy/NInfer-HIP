
import json,re
rows=json.load(open(r"D:\ninfer-hip-migrate\build\_symdelta.json"))
sel=[r for r in rows if not re.search(r"vec6kernel", r[1])]
sel.sort(key=lambda r:-(abs(r[3]-r[2])))
print("non-vec differing symbols:",len(sel))
for idx,n,a,b in sel[:25]:
    print("obj%-4d %6d -> %6d (%+d) | %s"%(idx,a,b,b-a,n[:100]))
