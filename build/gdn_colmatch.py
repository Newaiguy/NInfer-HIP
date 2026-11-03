"""对每个 token 列, CPU query@h_c 与引擎 query 每列 cos, 找最大匹配."""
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
BASE=12836608
u=np.frombuffer(open('build/hidden_t0.bin','rb').read(),dtype='<u2').astype('<u4')
h=(u<<np.uint32(16)).view('<f4').reshape(7,5120)
qkv_u=np.frombuffer(open('build/gdn_qkv.bin','rb').read(),dtype='<u2').astype('<u4')
qkv=(qkv_u<<np.uint32(16)).view('<f4').reshape(7,10240)
# 预反量化 query rows 0-511 (512 行) 一次
rows=512; W=np.zeros((rows,5120),np.float32)
for r in range(rows):
    off=HDR+BASE+r*2720
    for bb in range(20):
        b0=data[off+bb*136:off+(bb+1)*136]; W[r,bb*256:(bb+1)*256]=deq_iq4xs_block(b0)
print('W ready', W.shape)
for cc in range(7):
    cpu=W@h[cc]
    for ec in range(7):
        eng=qkv[ec][:rows]
        cos=np.dot(cpu,eng)/(np.linalg.norm(cpu)*np.linalg.norm(eng)+1e-9)
        if cos>0.5: print(f'h_col{cc} vs eng_col{ec}: cos={cos:.4f}')
print('done (无 >0.5 则全部不匹配)')
