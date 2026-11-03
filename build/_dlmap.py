import struct
def recs(p):
    d=open(p,"rb").read(); out=[]; i=0
    while i+72<=len(d):
        h=struct.unpack("<18i", d[i:i+72])
        tag=struct.pack("<15i",*h[:15]).split(b"\x00")[0].decode("latin1")
        dsz, layer, t = h[15], h[16], h[17]
        n=dsz*t
        out.append((tag, dsz, layer, t, d[i+72:i+72+n*2]))
        i+=72+n*2
    return out
a=recs("build/dl_a.bin"); b=recs("build/dl_b.bin")
k=0
for idx,(ra,rb) in enumerate(zip(a,b)):
    if ra[0]!="attn-raw": continue
    nd = 0 if ra[4]==rb[4] else 1
    print(f"rec#{idx:3d} attn-raw #{k:2d} d={ra[1]} t={ra[3]:6d} same={ra[4]==rb[4]}")
    k+=1
