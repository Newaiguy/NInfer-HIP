import struct, sys
def recs(p):
    d=open(p,"rb").read(); out=[]; i=0
    while i+72<=len(d):
        h=struct.unpack("<18i", d[i:i+72])
        tag=struct.pack("<15i",*h[:15]).split(b"\x00")[0].decode("latin1")
        dsz, layer, t = h[15], h[16], h[17]
        n=dsz*t
        body=d[i+72:i+72+n*2]
        out.append((tag, dsz, layer, t, body))
        i+=72+n*2
    return out
a=recs("build/dl_a.bin"); b=recs("build/dl_b.bin")
print("records", len(a), len(b))
print("tags", [r[0] for r in a[:12]])
for idx,(ra,rb) in enumerate(zip(a,b)):
    if ra[0]!=rb[0]:
        print("TAG MISMATCH at",idx,ra[0],rb[0]); break
    if ra[0]=="attn-raw" and ra[4]!=rb[4]:
        fa=struct.unpack("<%df"%ra[1]*0 if False else "<%de"%(len(ra[4])//2), ra[4])
        fb=struct.unpack("<%de"%(len(rb[4])//2), rb[4])
        diffs=[(i,x,y) for i,(x,y) in enumerate(zip(fa,fb)) if x!=y]
        print(f"*** attn-raw rec#{idx} d={ra[1]} t={ra[3]} ndiff={len(diffs)}/{len(fa)}")
        for i,x,y in diffs[:8]:
            print(f"    elem[{i}] head={i//ra[1]} dim={i%ra[1]} A={x:.6g} B={y:.6g}")
        hs=sorted(set(i//ra[1] for i,_,_ in diffs)); ds=sorted(set(i%ra[1] for i,_,_ in diffs))
        print(f"    heads affected={hs}")
        print(f"    dims affected count={len(ds)} first20={ds[:20]}")
        break
