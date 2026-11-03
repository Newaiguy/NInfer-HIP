
import struct, json, numpy as np
GG = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
ROW = 4200

def gguf_parse(path):
    f=open(path,'rb'); assert f.read(4)==b'GGUF'; struct.unpack('<I',f.read(4))[0]
    n_tensors,n_kv=struct.unpack('<QQ',f.read(16))
    def rstr():
        n=struct.unpack('<Q',f.read(8))[0]; return f.read(n).decode('utf-8','replace')
    def rval(t):
        if t in (0,7): return struct.unpack('<B',f.read(1))[0]
        if t==1: return struct.unpack('<b',f.read(1))[0]
        if t==2: return struct.unpack('<H',f.read(2))[0]
        if t==3: return struct.unpack('<h',f.read(2))[0]
        if t==4: return struct.unpack('<I',f.read(4))[0]
        if t==5: return struct.unpack('<i',f.read(4))[0]
        if t==6: return struct.unpack('<f',f.read(4))[0]
        if t==8: return rstr()
        if t==9:
            at=struct.unpack('<I',f.read(4))[0]; n=struct.unpack('<Q',f.read(8))[0]
            return [rval(at) for _ in range(n)]
        if t==10: return struct.unpack('<Q',f.read(8))[0]
        if t==11: return struct.unpack('<q',f.read(8))[0]
        if t==12: return struct.unpack('<d',f.read(8))[0]
        raise ValueError(t)
    for _ in range(n_kv):
        rstr(); t=struct.unpack('<I',f.read(4))[0]; rval(t)
    ts={}
    for _ in range(n_tensors):
        nm=rstr(); nd=struct.unpack('<I',f.read(4))[0]
        dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
        tt=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
        ts[nm]=(dims,tt,off)
    pos=f.tell(); ds=(pos+31)//32*32
    return f,ts,ds

def deq_q6k(buf, nblocks):
    # buf: nblocks*210 bytes
    out=[]
    for bi in range(nblocks):
        blk=buf[bi*210:(bi+1)*210]
        ql=np.frombuffer(blk[0:128],dtype=np.uint8).astype(np.int32)
        qh=np.frombuffer(blk[128:192],dtype=np.uint8).astype(np.int32)
        sc=np.frombuffer(blk[192:208],dtype=np.int8).astype(np.int32)
        d=float(np.frombuffer(blk[208:210],dtype=np.float16)[0])
        y=np.zeros(256,dtype=np.float32)
        o=0
        for half in range(2):
            qlh=ql[half*64:(half+1)*64]; qhh=qh[half*32:(half+1)*32]; sch=sc[half*8:(half+1)*8]
            for l in range(32):
                is_=l//16
                q1=((qlh[l]&0xF)|(((qhh[l]>>0)&3)<<4))-32
                q2=((qlh[l+32]&0xF)|(((qhh[l]>>2)&3)<<4))-32
                q3=((qlh[l]>>4)|(((qhh[l]>>4)&3)<<4))-32
                q4=((qlh[l+32]>>4)|(((qhh[l]>>6)&3)<<4))-32
                base=half*128
                y[base+l+0]=d*sch[is_+0]*q1
                y[base+l+32]=d*sch[is_+2]*q2
                y[base+l+64]=d*sch[is_+4]*q3
                y[base+l+96]=d*sch[is_+6]*q4
        out.append(y)
    return np.concatenate(out)

fg,ts,ds=gguf_parse(GG)
def ggv(name,row,nb=2):
    dims,tt,off=ts[name]
    fg.seek(ds+off+row*ROW); return deq_q6k(fg.read(nb*210),nb)

fa=open(ART,'rb'); fa.seek(0); head=fa.read(32); jl=struct.unpack('<Q',head[8:16])[0]
meta=json.loads(fa.read(jl)); objs={o['id']:o for o in meta['objects']}
aoff=objs['weight/000072']['offset']
def artv(row,nb=2):
    fa.seek(aoff+row*ROW); return deq_q6k(fa.read(nb*210),nb)

def cos(a,b):
    na=np.linalg.norm(a); nb_=np.linalg.norm(b)
    if na==0 or nb_==0: return 0.0
    return float(a@b/(na*nb_))

cands={
 'q[0]'   : ggv('blk.64.attn_q.weight',0),
 'q[6144]': ggv('blk.64.attn_q.weight',6144),
 'k[0]'   : ggv('blk.64.attn_k.weight',0),
 'v[0]'   : ggv('blk.64.attn_v.weight',0),
}
for name,v in cands.items():
    print("gguf %-8s norm=%.4f first5=%s" % (name, np.linalg.norm(v), np.round(v[:5],4)))
print()
for row in (0,6144,7168,12288,13312):
    a=artv(row)
    sims={k:cos(a,v) for k,v in cands.items()}
    best=max(sims,key=sims.get)
    print("art row %5d norm=%.4f first5=%s  best=%s" % (row, np.linalg.norm(a), np.round(a[:5],4), " ".join("%s:%.4f"%(k,v) for k,v in sims.items())))
