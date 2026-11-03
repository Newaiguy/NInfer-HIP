# layer13 半链验证：输入=引擎 gdn-in[10](token 0)，CPU 算 GDN+FFN，对比引擎 gdn[13]/mlp[13]
# 补 IQ1_M 反量化（mlp/gate）；q/k/v/z/output 格式 layer0-12 已验证
import numpy as np, struct, os, sys
os.chdir('D:/ninfer-hip-migrate/build')
if not os.path.exists('layers_fix.bin'):
    import shutil; shutil.copyfile('layer_l13.bin', 'layers_fix.bin')
exec(open('layer_bisect.py').read().split('if __name__')[0])

# ---- 补 IQ1_M 反量化 ----
iq1m_tbl = np.frombuffer(open('iq1s_grid.bin','rb').read(), dtype='<i1').reshape(2048,8).astype(np.float32)
def deq_iq1m_block(b0):
    sc = np.frombuffer(b0[48:56], dtype='<u2')
    su = (sc[0]>>12)|((sc[1]>>8)&0xF0)|((sc[2]>>4)&0xF00)|(sc[3]&0xF000)
    d = h2f(su)
    out = np.zeros(256, np.float32)
    qs = b0[0:32]; qh = b0[32:48]; y = 0
    for ib in range(8):
        dl1 = d*(2*((sc[ib//2]>>(6*(ib%2)+0))&0x7)+1)
        dl2 = d*(2*((sc[ib//2]>>(6*(ib%2)+3))&0x7)+1)
        qb = qs[4*ib:4*ib+4]; hb = qh[2*ib:2*ib+2]
        idx = [qb[0]|((hb[0]<<8)&0x700), qb[1]|((hb[0]<<4)&0x700),
               qb[2]|((hb[1]<<8)&0x700), qb[3]|((hb[1]<<4)&0x700)]
        dlt = [(-0.125 if (hb[0]&0x08) else 0.125), (-0.125 if (hb[0]&0x80) else 0.125),
               (-0.125 if (hb[1]&0x08) else 0.125), (-0.125 if (hb[1]&0x80) else 0.125)]
        for l in range(2): out[y:y+8] = dl1*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
        for l in range(2,4): out[y:y+8] = dl2*(iq1m_tbl[idx[l]]+dlt[l]); y += 8
    return out
DEQF['gguf_iq1_m'] = deq_iq1m_block
BB['gguf_iq1_m'] = 56

silu = lambda x: x/(1+np.exp(-x))
def get0(tag, l):
    d, t, p = RECS[(tag, l)]
    u = np.frombuffer(D[p:p+d*t*2], dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(t, d)  # [T, dim]

# layer13: gidx = 10 (3 attn before: 3,7,11 -> 13-3=10)
x_eng_in = get0('gdn-in', 10)  # [112, 5120] 引擎 layer13 输入
tok = 0
x = x_eng_in[tok].astype(np.float32)  # [5120]
print('input cos check: |gdn-in[10] tok0| =', np.linalg.norm(x))

# ---- CPU GDN (layer13) ----
def gdn_cpu_delta_tok(x, layer):
    k = 5120
    in_off,_,_ = obj_of(f'text/layers/{layer}/input_norm'); inw = read_bf16_obj(in_off,k)
    inv = 1.0/np.sqrt(np.mean(x.astype(np.float64)**2)+1e-6)
    h = (x.astype(np.float32)*float(inv)*(inw+1.0)).astype(np.float32)
    def proj(bk, rows):
        off2,sh2,fmt2 = obj_of(bk); return matmul_quant(off2, rows, k, fmt2, h)
    q = proj(f'text/layers/{layer}/gdn/query',2048)
    kk = proj(f'text/layers/{layer}/gdn/key',2048)
    v = proj(f'text/layers/{layer}/gdn/value',6144)
    z = proj(f'text/layers/{layer}/gdn/z',6144)
    conv_off,_,_ = obj_of(f'text/layers/{layer}/gdn/convolution')
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2],dtype='<u2').astype('<u4')
    W = (cu<<np.uint32(16)).view('<f4').reshape(4,10240)
    qkv = np.concatenate([q,kk,v])
    qkv_c = silu((W[3].astype(np.float64)*qkv.astype(np.float64)).astype(np.float32)).astype(np.float32)
    qc,kc,vc = qkv_c[:2048], qkv_c[2048:4096], qkv_c[4096:]
    qm = qc.reshape(16,128).astype(np.float64); km = kc.reshape(16,128).astype(np.float64)
    vm = vc.reshape(48,128).astype(np.float64)
    kn = km/np.sqrt((km*km).sum(-1,keepdims=True)+1e-6)
    qn = qm/np.sqrt((qm*qm).sum(-1,keepdims=True)+1e-6)
    o = np.zeros((48,128))
    for vh in range(48):
        o[vh] = (np.outer(vm[vh],kn[vh//3])@qn[vh//3])/np.sqrt(128)
    n_off,_,_ = obj_of(f'text/layers/{layer}/gdn/norm'); normw = read_bf16_obj(n_off,128)
    inv2 = 1.0/np.sqrt(np.mean(o**2,axis=1,keepdims=True)+1e-6)
    on = (o*inv2*normw[None,:]*silu(z.reshape(48,128))).astype(np.float32).ravel()
    out_off,_,ofmt = obj_of(f'text/layers/{layer}/gdn/output')
    return matmul_quant(out_off, 5120, 6144, ofmt, on)

gdn_delta = gdn_cpu_delta_tok(x, 13)
x_gdn = x + gdn_delta
eng_gdn = get0('gdn', 13)[tok].astype(np.float32)
print('layer13 GDN out: cos =', cos(x_gdn, eng_gdn), ' |x_gdn|=', np.linalg.norm(x_gdn))

# ---- CPU FFN (layer13, gate=IQ1_M) ----
def ffn_cpu_tok(x1, layer):
    k = 5120
    pan_off,_,_ = obj_of(f'text/layers/{layer}/post_attention_norm'); pan = read_bf16_obj(pan_off,k)
    inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2)+1e-6)
    h = x1.astype(np.float32)*float(inv)*(pan+1.0)
    gu_off,gu_sh,gu_fmt = obj_of(f'text/layers/{layer}/mlp/gate')
    up_off,up_sh,up_fmt = obj_of(f'text/layers/{layer}/mlp/up')
    dw_off,dw_sh,dw_fmt = obj_of(f'text/layers/{layer}/mlp/down')
    n = gu_sh[0]
    print(f'  gate fmt={gu_fmt} up={up_fmt} down={dw_fmt} n={n}')
    gate = matmul_quant(gu_off, n, k, gu_fmt, h)
    up = matmul_quant(up_off, n, k, up_fmt, h)
    act = silu(gate)*up
    down = matmul_quant(dw_off, 5120, n, dw_fmt, act)
    return x1.astype(np.float32)+down

x_mlp = ffn_cpu_tok(x_gdn, 13)
eng_mlp = get0('mlp', 13)[tok].astype(np.float32)
print('layer13 MLP out: cos =', cos(x_mlp, eng_mlp), ' |x_mlp|=', np.linalg.norm(x_mlp))