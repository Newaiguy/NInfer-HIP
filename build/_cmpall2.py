import os,glob,hashlib,struct
gz=r"D:\ninfer-hip-migrate\build\_gz"
cur=r"D:\ninfer-hip-migrate\build_nordc"
def h(p):
    b=bytearray(open(p,"rb").read())
    if len(b)>=8: b[4:8]=b"\x00\x00\x00\x00"
    return hashlib.sha256(bytes(b)).hexdigest()[:16]
diff=[];same=0
for a in sorted(glob.glob(os.path.join(gz,"*"))):
    n=os.path.basename(a); b=os.path.join(cur,n)
    if not os.path.exists(b): continue
    sa,sb=os.path.getsize(a),os.path.getsize(b)
    if sa==sb and h(a)==h(b): same+=1
    else: diff.append((n,sa,sb))
print("identical(after timestamp mask)=%d  differ=%d"%(same,len(diff)))
for n,sa,sb in diff: print("%-64s %9d -> %9d (%+d)"%(n,sa,sb,sb-sa))
