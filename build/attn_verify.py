# CPU 完整复刻 layer3 attention (T=7, batch=1) 并与引擎 dump 对拍.
import struct, numpy as np
HDR=249856; ART=r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
data=open(ART,'rb').read()
iq2xxs=[int(x) for x in np.frombuffer(open('iq2xxs_grid.bin','rb').read(),dtype='<u8')]
def h2f(u): return struct.unpack('<e',struct.pack('<H',u))[0]
def ksigns(v): return v ^ ((v.bit_count()&1)<<7)
def neg_bytes(g32,bits):
    ones=((bits&0xF)*0x00204081)&0x01010101
    r=((g32^(ones*0xFF))+ones)&0xFFFFFFFF
    return [(r>>(8*e))&0xFF for e in range(4)]
def deq_iq2xxs_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); out=np.zeros(256,np.float32)
    for u in range(8):
        idx=struct.unpack('<I',b0[2+8*u:6+8*u])[0]; aux=struct.unpack('<I',b0[6+8*u:10+8*u])[0]
        f0=d*(0.5+float(aux>>28))*0.25; base=u*32
        for l in range(4):
            g=iq2xxs[(idx>>(8*l))&0xFF]; gx=g&0xFFFFFFFF; gy=g>>32
            sg=ksigns((aux>>(7*l))&0x7F); w0=neg_bytes(gx,sg); w1=neg_bytes(gy,sg>>4)
            y=base+8*l
            for e in range(4):
                aa=w0[e]; out[y+e]=float(aa if aa<128 else aa-256)*f0
                aa=w1[e]; out[y+4+e]=float(aa if aa<128 else aa-256)*f0
    return out
def bf(name):
    u=np.frombuffer(open(name,'rb').read(),dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4')
q=bf('attn_q.bin').reshape(24,256)
k=bf('attn_k.bin').reshape(4,256)
v=bf('attn_v.bin').reshape(4,256)
g=bf('attn_gate.bin').reshape(24,256)
a=bf('attn_a.bin').reshape(24,256)
print('=== 引擎 dump ===')
print('q[0,0:8]=', np.round(q[0,:8],4))
print('k[0,0:8]=', np.round(k[0,:8],4))
print('v[0,0:8]=', np.round(v[0,:8],4))
print('gate[0,0:8]=', np.round(g[0,:8],4))
print('a[0,0:8]=', np.round(a[0,:8],4))
print('=== 单 token sanity: a[h] vs v[h//6] (softmax=1 时应一致) ===')
for h in range(6):
    vh=h//6
    c=np.dot(a[h],v[vh])/(np.linalg.norm(a[h])*np.linalg.norm(v[vh])+1e-30)
    print('  h%d->vh%d cos=%.4f |a|=%.4f |v|=%.4f' % (h,vh,c,np.linalg.norm(a[h]),np.linalg.norm(v[vh])))
