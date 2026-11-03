# 抽样验证深层 GDN/FFN：layer 15,24,37,50,63 (token0)
# 用引擎 gdn-in 作输入，CPU 反量化计算，对比引擎 gdn/mlp 输出
import numpy as np, struct, os, time
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
iq1m_tbl = np.frombuffer(open('iq1s_grid.bin','rb').read(), dtype='<i1').reshape(2048,8).astype(np.float32)
def deq_iq1m_block(b0):
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0]>>12)|((sc[1]>>8)&0xF0)|((sc[2]>>4)&0xF00)|(sc[3]&0xF000)
    d = struct.unpack('<e', struct.pack('<H', su))[0]
    out = np.zeros(256, np.float32)
    qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d*(2*((sc[ib//2]>>(6*(ib%2)+0))&0x7)+1)
        dl2 = d*(2*((sc[ib//2]>>(6*(ib%2)+3))&0x7)+1)
        qb = qs[4*ib:4*ib+4]; hb = qh[2*ib:2*ib+2]
        idx = [qb[0]|((hb[0]<<8)&0x700), qb[1]|((hb[0]<<4)&0x700), qb[2]|((hb[1]<<8)&0x700), qb[3]|((hb[1]<<4)&0x700)]
        dlt = [(-0.125 if (hb[0]&0x08) else 0.125), (-0.125 if (hb[0]&0x80) else 0.125), (-0.125 if (hb[1]&0x08) else 0.125), (-0.125 if (hb[1]&0x80) else 0.125)]
        for l in range(2): out[y:y+8] = dl1*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
        for l in range(2,4): out[y:y+8] = dl2*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
    return out
DEQF['gguf_iq1_m'] = deq_iq1m_block
BB['gguf_iq1_m'] = 56
silu = lambda x: x/(1+np.exp(-x))
attn = {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}
def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d)
# gidx for each gdn layer
def gidx_of(layer): return layer - sum(1 for q in attn if q < layer)
for layer in [15, 24, 37, 50, 63]:
    t0 = time.time()
    if layer in attn:
        fi = sum(1 for q in attn if q < layer)
        x = get0('attn-in', fi)[0].astype(np.float32)
        eng_mixer = get0('attn', layer)[0].astype(np.float32)
        # attn mixer 已验证, 这里验证 FFN
        x_mlp = ffn_cpu(eng_mixer, layer)
        eng_mlp = get0('mlp', layer)[0].astype(np.float32)
        print(f'layer{layer} (attn) MLP: cos={cos(x_mlp, eng_mlp):.8f} ({time.time()-t0:.0f}s)')
    else:
        g = gidx_of(layer)
        x = get0('gdn-in', g)[0].astype(np.float32)
        x_gdn = gdn_forward_cpu(x, layer)
        eng_gdn = get0('gdn', layer)[0].astype(np.float32)
        c1 = cos(x_gdn, eng_gdn)
        x_mlp = ffn_cpu(x_gdn, layer)
        eng_mlp = get0('mlp', layer)[0].astype(np.float32)
        c2 = cos(x_mlp, eng_mlp)
        print(f'layer{layer} (gdn g={g}): GDN={c1:.8f} MLP={c2:.8f} ({time.time()-t0:.0f}s)')
