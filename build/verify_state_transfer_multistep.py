# GDN state 跨步传递验证: state_in(s{n+1}) == state_in(s{n}) 经 step_n 更新
# 更新公式 (recurrent): st[vh] = alpha*st[vh] + delta⊗kn, delta = beta*(v - alpha*st@kn)
# 用引擎 dump 的 q/k/v (经 conv) 计算。对比 gdn_state_in_gidx_s{n} -> s{n+1}
import numpy as np, os
os.chdir('D:/ninfer-hip-migrate/build')
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x / (1 + np.exp(-x))
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def bf16_file(name, shp):
    u = np.frombuffer(open(name, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4').reshape(*shp)
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1] // 256; rb = nblk * bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r * rb
        M[r] = np.concatenate([deqfn(data[base + bb * bpb:base + (bb + 1) * bpb]) for bb in range(nblk)])
    return M

Dd, Hq, Hv = 128, 16, 48
def l2norm(xm): return xm / np.sqrt((xm * xm).sum(axis=-1, keepdims=True) + 1e-6)

def gdn_step_state(gidx, step, st_in):
    """用引擎 q/k/v dump (经 conv) + state_in 计算 step 后的 state 末态."""
    real = gidx + gidx // 3
    # x (该层 step 的输入) = mlp[real-1] or embed; 用 gdn_xprobe? 简化: 用 state dump 算需要 q/k/v
    # 直接读引擎 dump 的 gdn_q/k/v (post-conv)? 检查文件名
    # 用 gdn_mixer_decode 的方法: 需要 x。x 来自 layers_dec mlp[real-1] (tt=1)
    # 借用 verify_decode_all_layers 的读法
    return None  # 占位

# 换一种方式: 直接用 gdn_mixer_decode 的内部 (它读 state_in_s1 + 算 qkv -> 更新)
# 现在验证: 把 state 更新逻辑抽出来, 输入 = state_in_s{n} + x(step n), 输出与 state_in_s{n+1} 对比
import struct
D = open('layers_dec.bin.bin', 'rb').read()
recs = {}; pos = 0
while pos + 72 <= len(D):
    h2 = struct.unpack('<18i', D[pos:pos + 72]); d, ll, tt = h2[15], h2[16], h2[17]
    tag = D[pos:pos + 15].split(b'\0')[0].decode('ascii', 'replace')
    recs.setdefault((tag, ll), []).append((d, tt, pos + 72)); pos += 72 + d * tt * 2
def get_dec(tag, ll):
    for d, tt, p in recs.get((tag, ll), []):
        if tt == 1:
            u = np.frombuffer(D[p:p + d * tt * 2], dtype='<u2').astype('<u4')
            return (u << np.uint32(16)).view('<f4')
    return None

def gdn_mixer_full(x, gidx, state_step):
    """完整 GDN mixer: 返回更新后的 state 末态 (48,128,128)"""
    real = gidx + gidx // 3
    in_off, _, _ = obj_of('text/layers/%d/input_norm' % real)
    inw = read_bf16_obj(in_off, 5120).astype(np.float64)
    x = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + 1e-6)
    h = (x * inv * (1.0 + inw)[None, :])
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
    qW = deqmat('text/layers/%d/gdn/query' % real, 2048); kW = deqmat('text/layers/%d/gdn/key' % real, 2048)
    vW = deqmat('text/layers/%d/gdn/value' % real, 6144); zW = deqmat('text/layers/%d/gdn/z' % real, 6144)
    h32 = h.astype(np.float32)
    q = h32 @ qW.T; k = h32 @ kW.T; v = h32 @ vW.T; z = h32 @ zW.T
    qkv = np.concatenate([q, k, v], axis=1)
    csi = bf16_file('conv_state_in_%d_s%d.bin' % (gidx, state_step), (3, 10240)).astype(np.float32)
    conv_off, conv_sh, _ = obj_of('text/layers/%d/gdn/convolution' % real)
    taps, ch = conv_sh[0], conv_sh[1]
    cu = np.frombuffer(data[HDR + conv_off:HDR + conv_off + taps * ch * 2], dtype='<u2').astype('<u4')
    Wc = (cu << np.uint32(16)).view('<f4').reshape(taps, ch)
    allq = np.concatenate([csi, qkv.astype(np.float32)], axis=0)
    co = np.zeros((1, ch), np.float32)
    for i in range(taps): co += Wc[i][None, :] * allq[i:i + 1]
    qkv_c = silu(co)
    qc_, kc_, vc_ = qkv_c[:, :2048], qkv_c[:, 2048:4096], qkv_c[:, 4096:]
    st0 = np.fromfile('gdn_state_in_%d_s%d.bin' % (gidx, state_step), dtype='<f4').reshape(48, 128, 128).astype(np.float64)
    qm = qc_.reshape(1, Hq, Dd); km = kc_.reshape(1, Hq, Dd); vm = vc_.reshape(1, Hv, Dd)
    kn = l2norm(km); qn = l2norm(qm)
    st = st0.copy()
    for vh in range(Hv):
        qh = vh // (Hv // Hq)
        alpha = float(np.exp(g_all[0, vh])); bv = float(beta_all[0, vh])
        partial = st[vh] @ kn[0, qh]
        delta = bv * (vm[0, vh] - alpha * partial)
        st[vh] = alpha * st[vh] + np.outer(delta, kn[0, qh])
    return st, st0

# 验证 state 传递: 对 gidx=0, 用 step1(s1) 的输入更新 state_in(s1) -> 末态, 对比 state_in(s2)
for gidx in [0, 5, 20, 35, 47]:
    real = gidx + gidx // 3
    # step1 的 x = mlp[real-1] (real=0 时是 embed-d)
    if real == 0:
        x1 = get_dec('embed-d', -1)
    else:
        x1 = get_dec('mlp', real - 1)
    # step2 的 x = mlp[real-1] 的下一次调用? 不行, layers_dec 只有一轮 decode.
    # 改用引擎 dump: gdn_x_after 是 step 内的输出, 而 state 跨步需要不同 step 的 x.
    # 简化: 直接验证 state_in(s{n+1}) 是否 = state_in(s{n}) + conv/qkv 更新 (用同一步的 q/k/v)
    # 但不同 step 的 x 不同 -> 需要每步的 x. layers_dec 只有 1 轮.
    # 无法从当前 dump 验证跨步 state. 需要 GPU probe dump 每 step 的 x/state.
    break

print('结论: 当前 dump 只有单轮 decode (layers_dec tt=1), 无法验证跨步 state 传递.')
print('需要 GPU probe: 每 step dump gdn 输入 x + state_in, 才能验证 s{n}->s{n+1} 传递链.')