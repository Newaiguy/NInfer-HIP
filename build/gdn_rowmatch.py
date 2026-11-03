"""行级匹配: 引擎 query 行 vs CPU 权重行 (同一 h) 的最匹配行号."""
import struct, numpy as np
HDR=249856
data=open(r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer','rb').read()
TABLE=np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,9,18,28,39,53,69,88],dtype=np.int8)
def h2f(u): return struct.unpack('<e', struct.pack('<H', u))[0]
def deq_iq4xs_block(b0):
    d=h2f(struct.unpack('<H',b0[0:2])[0]); sh=struct.unpack('<H',b0[2:4])[0]; sc_l=b0[4:8]
    out=np.zeros(256,np.float32)
    for u in range(8):
        ls=(sc_l[u//2]>>(4*(u&1))&0xF)|(((sh>>(2*u))&3)<<4); s=d*float(ls-32)
        lo0,lo1=struct.unpack('<II',b0[8+16*u:16+16*u]); hi0,hi1=struct.unpack('<II',b0[16+16*u:24+16*u])
        qs=[lo0,lo1,hi0,hi1]; base=u*32
        for j in range(4):
            qj=qs[j]
            for k in range(8): out[base+j*8+k]=float(TABLE[(qj>>(4*k))&0xF])*s
    return out
BASE=12836608; ROWBYTES=2720
# 预反量化 256 行 (query 0-255)
W=np.zeros((512,5120),np.float32)
for r in range(512):
    off=HDR+BASE+r*ROWBYTES
    for bb in range(20):
        b0=data[off+bb*136:off+(bb+1)*136]; W[r,bb*256:(bb+1)*256]=deq_iq4xs_block(b0)
u=np.frombuffer(open('build/hidden_t0.bin','rb').read(),dtype='<u2').astype('<u4')
h=(u<<np.uint32(16)).view('<f4').reshape(7,5120)
qkv_u=np.frombuffer(open('build/gdn_qkv.bin','rb').read(),dtype='<u2').astype('<u4')
qkv=(qkv_u<<np.uint32(16)).view('<f4').reshape(7,10240)
hcol=h[6]
cpu_rows=W@hcol  # [512]
eng=qkv[6][:512]
print('引擎 query[0:16] absmax:', np.abs(qkv[6][:512]).max())
# 每 32 行一段, 看引擎段与 CPU 段的匹配
for seg in range(16):
    e0=seg*32; ee=eng[e0:e0+32]
    # 找 CPU 中最匹配的 32 行段
    best=-1; bestcos=-9
    for cs in range(512-32):
        cc=cpu_rows[cs:cs+32]
        cos=np.dot(ee,cc)/(np.linalg.norm(ee)*np.linalg.norm(cc)+1e-9)
        if cos>bestcos: bestcos=cos; best=cs
    print(f'eng段{seg:2d}(行{e0:3d}-{e0+31}): best_cpu行段={best}-{best+31} cos={bestcos:.4f}')
