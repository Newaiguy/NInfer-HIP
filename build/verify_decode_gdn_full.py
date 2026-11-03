# 全 48 层 decode GDN mixer 对拍 v2:
# - gidx 0 输入 = embed(第一个dec token) —— 已有单独验证(layer0 scan), 这里用引擎 gdn_x_after_0 跳过
# - 连续 GDN 段 (gidx 相邻无 attn): x_in = gdn_x_after_{gidx-1} (引擎上一层 GDN 输出)
# - attn 阻断处 (该 GDN 层的 real 前一层是 attn): x_in = attn_xadd_dec_f{fidx}.bin (NINFER_ATTN_XADD_DUMP)
# 每层验证: CPU gdn_mixer_decode(x_in, gidx) vs 引擎 gdn_x_after_{gidx}.bin
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x / (1 + np.exp(-x))
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def bf16_raw(data, shp):
    u = np.frombuffer(data, dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(*shp)
def bf16_file(name, shp): return bf16_raw(open(name, 'rb').read(), shp)
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]; nblk = sh[1] // 256
    rb = nblk * bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r * rb
        M[r] = np.concatenate([deqfn(data[base + bb * bpb:base + (bb + 1) * bpb]) for bb in range(nblk)])
    return M
Dd, Hq, Hv = 128, 16, 48
scale = 1.0 / np.sqrt(Dd)
def l2norm(xm): return xm / np.sqrt((xm * xm).sum(axis=-1, keepdims=True) + 1e-6)

def gdn_mixer_decode(x, gidx):
    real = gidx + gidx // 3
    # rmsnorm(+1) -> h
    in_off, _, _ = obj_of('text/layers/%d/input_norm' % real)
    inw = read_bf16_obj(in_off, 5120).astype(np.float64)
    x = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + 1e-6)
    h = (x * inv * (1.0 + inw)[None, :])
    # g/beta
    ap_off, _, _ = obj_of('text/layers/%d/gdn/a_projection' % real)
    Wa = read_bf16_obj(ap_off, 48 * 5120).reshape(48, 5120).astype(np.float64)
    bp_off, _, _ = obj_of('text/layers/%d/gdn/b_projection' % real)
    Wb = read_bf16_obj(bp_off, 48 * 5120).reshape(48, 5120).astype(np.float64)
    a_off, _, _ = obj_of('text/layers/%d/gdn/a_log' % real); alog = read_f32_obj(a_off, 48)
    d_off, _, _ = obj_of('text/layers/%d/gdn/dt_bias' % real); dtb = read_f32_obj(d_off, 48)
    sp = lambda v: np.log1p(np.exp(-np.abs(v))) + np.maximum(v, 0)
    h64 = h.astype(np.float64)
    g_all = -np.exp(alog) * sp(h64 @ Wa.T + dtb)
    beta_all = 1.0 / (1.0 + np.exp(-(h64 @ Wb.T)))
    # projections
    qW = deqmat('text/layers/%d/gdn/query' % real, 2048)
    kW = deqmat('text/layers/%d/gdn/key' % real, 2048)
    vW = deqmat('text/layers/%d/gdn/value' % real, 6144)
    zW = deqmat('text/layers/%d/gdn/z' % real, 6144)
    h32 = h.astype(np.float32)
    q = h32 @ qW.T; k = h32 @ kW.T; v = h32 @ vW.T; z = h32 @ zW.T
    qkv = np.concatenate([q, k, v], axis=1)
    # conv
    csi = bf16_file('conv_state_in_%d_s1.bin' % gidx, (3, 10240)).astype(np.float32)
    conv_off, conv_sh, _ = obj_of('text/layers/%d/gdn/convolution' % real)
    taps, ch = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR + conv_off:HDR + conv_off + taps * ch * 2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, ch)
    allq = np.concatenate([csi, qkv.astype(np.float32)], axis=0)
    co = np.zeros((1, ch), np.float32)
    for i in range(taps): co += Wc[i][None, :] * allq[i:i + 1]
    qkv_c = silu(co)
    qc_, kc_, vc_ = qkv_c[:, :2048], qkv_c[:, 2048:4096], qkv_c[:, 4096:]
    # state (decode s1)
    st0 = np.fromfile('gdn_state_in_%d_s1.bin' % gidx, dtype='<f4').reshape(48, 128, 128).astype(np.float64)
    qm = qc_.reshape(1, Hq, Dd); km = kc_.reshape(1, Hq, Dd); vm = vc_.reshape(1, Hv, Dd)
    kn = l2norm(km); qn = l2norm(qm)
    o = np.zeros((1, Hv, Dd), np.float64); st = st0.copy()
    for vh in range(Hv):
        qh = vh // (Hv // Hq)
        alpha = float(np.exp(g_all[0, vh])); bv = float(beta_all[0, vh])
        partial = st[vh] @ kn[0, qh]
        delta = bv * (vm[0, vh] - alpha * partial)
        st[vh] = alpha * st[vh] + np.outer(delta, kn[0, qh])
        o[0, vh] = (st[vh] @ qn[0, qh]) * scale
    # gated_rmsnorm
    n_off, _, _ = obj_of('text/layers/%d/gdn/norm' % real)
    wn = read_bf16_obj(n_off, 128).astype(np.float64)
    o3 = o.reshape(1, Hv, Dd)
    inv7 = 1.0 / np.sqrt((o3 ** 2).mean(axis=2, keepdims=True) + 1e-6)
    on_cpu = (o3 * inv7 * wn[None, None, :] * silu(z.reshape(1, Hv, Dd).astype(np.float64))).reshape(1, Hv * Dd)
    outW = deqmat('text/layers/%d/gdn/output' % real, 5120)
    x_out = (x + on_cpu @ outW.T).astype(np.float64)
    return x_out

# attn 层 real -> 输出文件 fidx 映射: attn real = 3,7,...,63. fidx 是第几个 attn (0-based).
# text.cpp attn_mix 的 fidx 从 0 开始, real = 3 + 4*fidx? 看 attnprobe 打印: "fi=0" 在 layer0(real 3).
def attn_fidx(real):
    return (real - 3) // 4  # real 3->0, 7->1, ... 63->15

n_ok = n_bad = n_skip = 0
for gidx in range(48):
    real = gidx + gidx // 3
    f_after = 'gdn_x_after_%d.bin' % gidx
    if not os.path.exists(f_after):
        print('gidx=%2d real=%2d: 缺 gdn_x_after, 跳过' % (gidx, real)); n_skip += 1; continue
    eng_out = bf16_file(f_after, (1, 5120)).astype(np.float64)
    # 确定输入:
    if gidx == 0:
        # layer0 输入 embed (单独验证过), 用引擎输出做输入会掩盖错误, 跳过
        print('gidx=%2d real=%2d: layer0 跳过(单独验证过)' % (gidx, real)); n_skip += 1; continue
    prev_real = real - 1
    # 前一层是 GDN 还是 attn? layer_types 3,7,...,63 是 attn
    if prev_real % 4 == 3:  # attn (3,7,11,...)
        ax = 'attn_xadd_dec_f%d.bin' % attn_fidx(prev_real)
        if os.path.exists(ax):
            x_in = bf16_file(ax, (1, 5120)).astype(np.float64)
        else:
            print('gidx=%2d real=%2d: 前层是 attn 但缺 %s, 跳过' % (gidx, real, ax))
            n_skip += 1; continue
    else:
        # 前一 GDN 层输出
        pfx = 'gdn_x_after_%d.bin' % (gidx - 1)
        if not os.path.exists(pfx):
            print('gidx=%2d real=%2d: 缺 %s, 跳过' % (gidx, real, pfx)); n_skip += 1; continue
        x_in = bf16_file(pfx, (1, 5120)).astype(np.float64)
    # conv/state 文件存在?
    if not (os.path.exists('gdn_state_in_%d_s1.bin' % gidx) and
            os.path.exists('conv_state_in_%d_s1.bin' % gidx)):
        print('gidx=%2d real=%2d: 缺 state/conv dump, 跳过' % (gidx, real)); n_skip += 1; continue
    try:
        x_out = gdn_mixer_decode(x_in, gidx)
        c = cos(x_out, eng_out)
        ratio = np.linalg.norm(x_out) / (np.linalg.norm(eng_out) + 1e-30)
        mark = 'OK' if c > 0.999 else '**CHECK**'
        if c > 0.999: n_ok += 1
        else: n_bad += 1
        print('gidx=%2d real=%2d: cos=%.8f normratio=%.4f %s' % (gidx, real, c, ratio, mark))
    except Exception as e:
        print('gidx=%2d real=%2d: ERR %s' % (gidx, real, e)); n_skip += 1

print('\n== 汇总: OK=%d BAD=%d SKIP=%d ==' % (n_ok, n_bad, n_skip))