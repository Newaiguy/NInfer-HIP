import io,sys
p=sys.argv[1]
t=io.open(p,encoding="utf-8",errors="replace").read()
print("LEN",len(t))
for l in t.splitlines():
    if any(k in l for k in ("[dflash","===END","ltk","error","Error")):
        print(l[:190])
