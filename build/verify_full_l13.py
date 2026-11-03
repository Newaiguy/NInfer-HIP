# 完整 64 层 prefill 链验证（token0）：CPU 参考数值 vs 新 exe dump（layer_l13.bin）
# token0 的 GDN conv history 为空 => gdn_forward_cpu 精确（layer_bisect 自带 T=1 版本）
# attn 层用引擎 attn 输出（attn 已多轮验证 cos≈1.0）
import numpy as np, struct, sys, os
os.chdir('D:/ninfer-hip-migrate/build')
if not os.path.exists('layers_fix.bin'):
    import shutil; shutil.copyfile('layer_l13.bin','layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])

# IQ1_M 反量化（mlp/gate, layer13+）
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
    return (u << np.uint32(16)).view('<f4').reshape(t, d)  # [T,dim]

# ---- CPU 全链 (token 0) ----
x = get0('embed', -1)[0].astype(np.float32)
print('start embed[0] norm:', np.linalg.norm(x))
gidx = 0; worst = 1.0; div = None
for layer in range(64):
    if layer in attn:
        eng_attn = get0('attn', layer)[0].astype(np.float32)
        x = ffn_cpu(eng_attn, layer)   # attn 输出已验证，继续 CPU FFN
    else:
        c = cos(x, get0('gdn-in', gidx)[0])
        if c < worst: worst = c
        if c < 0.999 and div is None: div = (layer, gidx, c)
        x = gdn_forward_cpu(x, layer)  # 含残差 x+delta
        x = ffn_cpu(x, layer)
        gidx += 1
    if layer % 8 == 0:
        print(f'  layer {layer}: worst cos={worst:.6f}' + ('  <== DIVERGE at '+str(div) if div else ''))
print('final norm:', np.linalg.norm(x))
if div: print('DIVERGE at layer', div)

# ---- lm_head 采样对比 ----
eng_logits = np.fromfile('layer_l13_prefill_logits.bin', dtype='<u2').astype('<u4')
eng_logits = (eng_logits << np.uint32(16)).view('<f4')
eng_top20 = np.argsort(eng_logits)[-20:][::-1]
print('eng top20:', eng_top20[:8].tolist(), '...')

def lmhead_sample(x, idxs):
    fn_off,_,_ = obj_of('text/final_norm'); fnw = read_bf16_obj(fn_off,5120)
    inv = 1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
    xf = (x*inv*(fnw+1.0)).astype(np.float32)
    oh_off,_,_ = obj_of('text/output_head')
    nblk2 = 5120//256; rb2 = nblk2*144
    lg = np.zeros(len(idxs))
    for j,r in enumerate(idxs):
        rowoff = oh_off + r*rb2; acc = 0.0
        for bb in range(nblk2):
            b0 = data[HDR+rowoff+bb*144:HDR+rowoff+(bb+1)*144]
            acc += float(np.dot(deq_q4k_block(b0), xf[bb*256:(bb+1)*256]))
        lg[j] = acc
    return lg

idxs = sorted(set(list(map(int, eng_top20)) + [248046,248045,760,71093,2,9419,9906,98330,117]))
cpu_lg = lmhead_sample(x, idxs)
rank = np.argsort(cpu_lg)[::-1]
print('CPU top among sampled:')
for i in rank[:8]:
    mark = ' <== ENG-TOP' if idxs[i] in eng_top20[:5] else ''
    print(f'  token {idxs[i]}: cpu={cpu_lg[i]:.3f}{mark}')
print('CPU argmax:', idxs[rank[0]], ' eng argmax:', eng_top20[0])