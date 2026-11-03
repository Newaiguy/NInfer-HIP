# 官方 ggml-cuda vec_dot_iq1_m_q8_1 的精确 Python 移植，对拍 engine layer13 gate
import sys; exec(open('layer_bisect.py').read().split('if __name__')[0])
import struct, numpy as np, gguf

# GPU grid: 0/1 编码 (每字节 0/1)
src=open(r'D:\ninfer-hip-migrate\ninfer\third_party\ggml-quants\src\ggml-common.h').read()
import re
m=re.search(r'GGML_TABLE_BEGIN\(uint32_t, iq1s_grid_gpu, NGRID_IQ1S\)(.*?)GGML_TABLE_END', src, re.S)
gvals=[int(x,16) for x in re.findall(r'0x[0-9a-fA-F]+', m.group(1))]
grid_gpu=np.array(gvals, dtype=np.uint32)

def dot_iq1m_gpu(qs_buf, qh_buf, sc_buf, q8, iqs, d_w):
    """q8: list of 8 int8 activations. d_w: 权重 scale (d). Returns dot."""
    qs_packed = np.frombuffer(qs_buf,dtype=np.uint8)
    qh = np.frombuffer(qh_buf,dtype=np.uint8)
    sc = np.frombuffer(sc_buf,dtype=np.uint16)
    sumi=[0,0]; sumf=[0.0,0.0]
    # 8 个激活字节，每 4 字节一组 u0/u1
    for l0 in range(0,8,2):
        qhl = int(qh[2*iqs + l0//4] >> (4*((l0//2)%2)))
        qidx = int(qs_packed[l0//2]) | ((qhl & 0x07) << 8)
        grid = int(grid_gpu[qidx])
        grid0 = (grid >> 0) & 0x0F0F0F0F
        grid1 = (grid >> 4) & 0x0F0F0F0F
        u0 = q8[l0+0]; u1 = q8[l0+1]
        # dp4a: 字节点积
        g0b = np.array([(grid0>>(8*j))&0xFF for j in range(4)],dtype=np.int32)
        g1b = np.array([(grid1>>(8*j))&0xFF for j in range(4)],dtype=np.int32)
        u0b = np.array([(u0>>(8*j))&0xFF for j in range(4)],dtype=np.int32)
        u1b = np.array([(u1>>(8*j))&0xFF for j in range(4)],dtype=np.int32)
        sumi[l0//4] += int(np.dot(g0b,u0b)) + int(np.dot(g1b,u1b))
        delta = -1.0 + 0.125 - (qhl & 0x08)*(2*0.125/8)
        sumy = int(u0b.sum()) + int(u1b.sum())
        sumf[l0//4] += delta*sumy
    tmp = int(sc[iqs//2] >> (6*(iqs%2)))
    sc0 = 2*((tmp>>0)&7)+1; sc1 = 2*((tmp>>3)&7)+1
    return d_w * ((sumi[0]+sumf[0])*sc0 + (sumi[1]+sumf[1])*sc1)
