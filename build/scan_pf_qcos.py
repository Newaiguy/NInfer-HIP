# 扫描多个 GDN 层的 q 投影 cos：引擎 dump vs CPU dequant（同 13:22 run）
import numpy as np, struct, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(name, shp):
    u=np.fromfile(name,dtype='<u2').astype('<u4')
    return (u<<np.uint32(16)).view('<f4').reshape(*shp)
def dw(bk, rows):
    off,sh,fmt = obj_of(bk)
    bpb=BB[fmt]; deqfn=DEQF[fmt]; nblk=sh[1]//256; rb=nblk*bpb
    M=np.zeros((rows,sh[1]),np.float32)
    for r in range(rows):
        base=HDR+off+r*rb
        M[r]=np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M
import glob
for gidx in [0, 1, 2, 4, 5, 10, 14, 20, 28, 38, 45, 47]:
    qf = f'gdn_pf_q_{gidx}.bin'
    if not os.path.exists(qf):
        print(f'gidx {gidx}: no dump'); continue
    q_eng = bf16(qf, (112, 2048)).astype(np.float32)
    layer = gidx + sum(1 for a in [3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63] if a <= gidx + 0)
    # 真实 layer: gidx 0 对应 layer 0 (GDN), 之后跳 attn
    layer = 0
    for l in range(64):
        if l in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}: continue
        if gidx == 0: layer = l; break
        gidx_cur = gidx
    # gidx -> real layer
    real = None; gi = 0
    for l in range(64):
        if l in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63}: continue
        if gi == gidx: real = l; break
        gi += 1
    if real is None: continue
    h_eng = bf16(f'gdn_pf_h_{gidx}.bin', (112,5120)).astype(np.float32)
    in_off,_,_ = obj_of(f'text/layers/{real}/input_norm'); inw = read_bf16_obj(in_off, 5120)
    # token0 反推 x
    h0 = h_eng[0]; y0 = h0/(inw+1.0); s = 1.0
    for _ in range(80):
        xr = y0*s; s = float(np.sqrt(np.mean(xr.astype(np.float64)**2)+1e-6))
    x0 = (y0*s).astype(np.float32)
    try:
        qW = dw(f'text/layers/{real}/gdn/query', 2048)
        q_pre = x0 @ qW.T
    except Exception as e:
        print(f'gidx {gidx} (layer {real}): ERR {str(e)[:40]}'); continue
    # conv 后对比（引擎 q is conv 后）
    conv_off,conv_sh,_ = obj_of(f'text/layers/{real}/gdn/convolution')
    taps,ch = conv_sh[0],conv_sh[1]
    cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+taps*ch*2],dtype='<u2').astype('<u4')
    Wc = (cu<<np.uint32(16)).view('<f4').reshape(taps,ch)
    # token0 state=0: 只需 Wc[3]*qkv
    qkv_pre = np.concatenate([q_pre,
                              x0 @ dw(f'text/layers/{real}/gdn/key',2048).T,
                              x0 @ dw(f'text/layers/{real}/gdn/value',6144).T])
    q_conv = silu(Wc[3]*qkv_pre)[:2048]
    c = cos(q_conv, q_eng[0])
    fmt = obj_of('text/layers/%d/gdn/query' % real)[2]
    print('gidx %2d layer %2d qfmt=%-10s q cos=%.6f' % (gidx, real, fmt, c))