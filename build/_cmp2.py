import struct, sys
def load(path):
    recs=[]
    with open(path,'rb') as f: data=f.read()
    off=0
    while off+72<=len(data):
        hdr=data[off:off+72]
        tag=hdr[0:15].split(b'\x00')[0].decode('latin1')
        d,layer,t=struct.unpack('<iii',hdr[60:72])
        off+=72
        n=d*t*2
        if off+n>len(data): break
        recs.append((tag,layer,d,t,data[off:off+n]))
        off+=n
    return recs
def col0(rec):
    tag,layer,d,t,buf=rec
    return struct.unpack('<%de'%(d), buf[0:d*2])
a=load(sys.argv[1]); b=load(sys.argv[2])
as_=int(sys.argv[3]); bs=int(sys.argv[4]); n=int(sys.argv[5]) if len(sys.argv)>5 else 0
if n==0: n=min(len(a)-as_, len(b)-bs)
print("ar recs %d (from %d)  vf recs %d (from %d)  compare %d"%(len(a),as_,len(b),bs,n))
bad=0
for i in range(n):
    ra=a[as_+i]; rb=b[bs+i]
    if (ra[0],ra[1])!=(rb[0],rb[1]):
        print("MISALIGN %d: ar=%s vf=%s"%(i,(ra[0],ra[1]),(rb[0],rb[1])))
        bad+=1
        if bad>5: break
        continue
    x=col0(ra); y=col0(rb)
    mx=max(abs(p-q) for p,q in zip(x,y))
    ss=max(abs(p) for p in x) or 1.0
    mean=sum(abs(p-q) for p,q in zip(x,y))/len(x)
    flag=" <<< DIFF" if mx>0 else ""
    if mx>0: bad+=1
    print("%3d %-10s L%-3d t=%d maxdiff=%.6g mean=%.6g rel=%.4g%s"%(i,ra[0],ra[1],ra[3],mx,mean,mx/ss,flag))
    if bad>3 and mx>0:
        print("(stopping after first few diffs)"); break