
import struct, json, hashlib
GG = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
ROW = 4200  # 5120 elems / 256 * 210 bytes (Q6_K)

def gguf_parse(path):
    f = open(path,'rb')
    assert f.read(4)==b'GGUF'
    ver = struct.unpack('<I', f.read(4))[0]
    n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
    def rd_str():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8','replace')
    def rd_val(t):
        if t==0: return struct.unpack('<B',f.read(1))[0]
        if t==1: return struct.unpack('<b',f.read(1))[0]
        if t==2: return struct.unpack('<H',f.read(2))[0]
        if t==3: return struct.unpack('<h',f.read(2))[0]
        if t==4: return struct.unpack('<I',f.read(4))[0]
        if t==5: return struct.unpack('<i',f.read(4))[0]
        if t==6: return struct.unpack('<f',f.read(4))[0]
        if t==7: return struct.unpack('<B',f.read(1))[0]
        if t==8: return rd_str()
        if t==9:
            at=struct.unpack('<I',f.read(4))[0]; n=struct.unpack('<Q',f.read(8))[0]
            return [rd_val(at) for _ in range(n)]
        if t==10: return struct.unpack('<Q',f.read(8))[0]
        if t==11: return struct.unpack('<q',f.read(8))[0]
        if t==12: return struct.unpack('<d',f.read(8))[0]
        raise ValueError(t)
    for _ in range(n_kv):
        rd_str(); t=struct.unpack('<I',f.read(4))[0]; rd_val(t)
    ts={}
    for _ in range(n_tensors):
        name=rd_str(); nd=struct.unpack('<I',f.read(4))[0]
        dims=[struct.unpack('<Q',f.read(8))[0] for _ in range(nd)]
        tt=struct.unpack('<I',f.read(4))[0]; off=struct.unpack('<Q',f.read(8))[0]
        ts[name]=(dims,tt,off)
    pos=f.tell()
    data_start=(pos+31)//32*32
    return f, ts, data_start

fg, ts, ds = gguf_parse(GG)
def gg_bytes(name, row, n=ROW):
    dims,tt,off = ts[name]
    fg.seek(ds+off+row*ROW)
    return fg.read(n)

fa = open(ART,'rb')
fa.seek(0); head=fa.read(32); jl=struct.unpack('<Q', head[8:16])[0]
meta=json.loads(fa.read(jl))
objs={o['id']:o for o in meta['objects']}
o=objs['weight/000072']; aoff=o['offset']
def art_bytes(row, n=ROW):
    fa.seek(aoff+row*ROW)
    return fa.read(n)

def h(b): return hashlib.sha256(b).hexdigest()[:16]

refs = {
 'gguf q row0'   : gg_bytes('blk.64.attn_q.weight', 0),
 'gguf q row6144': gg_bytes('blk.64.attn_q.weight', 6144),
 'gguf q row12287': gg_bytes('blk.64.attn_q.weight', 12287),
 'gguf k row0'   : gg_bytes('blk.64.attn_k.weight', 0),
 'gguf v row0'   : gg_bytes('blk.64.attn_v.weight', 0),
 'gguf v row1023': gg_bytes('blk.64.attn_v.weight', 1023),
}
print("=== gguf reference row hashes ===")
for k,v in refs.items(): print(" ", k, h(v))

print("=== artifact packed rows ===")
for row in (0, 6143, 6144, 7167, 7168, 12287, 12288, 13311, 13312, 14335):
    b = art_bytes(row)
    tag=''
    for k,v in refs.items():
        if b == v: tag = '  == ' + k
    print("  art row %5d %s%s" % (row, h(b), tag))
