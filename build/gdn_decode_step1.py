# decode 第 1 步 GDN scan 对拍（同 run layer_all6 + gdn_state_in_0 + gdn_q/k/v_0）
# 数据布局（同 run 08:54 dump）:
#   gdn_q_0.bin = qc [2048] bf16 = conv 后 q（16 heads × 128）
#   gdn_k_0.bin = kc [2048] bf16
#   gdn_v_0.bin = vc [6144] bf16（48 value heads × 128）
#   gdn_g_0.bin / gdn_beta_0.bin = g/beta [48] fp32
#   gdn_state_in_0.bin = decode 读到的 recurrent state [128,128,48] fp32（ne0==128 错误！
#     实际 tensor ne=[128,128,48], 布局 [state_h, state_d?, ...] 需按 48*128*128 展开确认）
#   gdn_o_0.bin = decode 输出 o [6144] bf16（48 value heads × 128）
# 帧式: o[vh] = state[vh]^T @ qn[qh] * scale, state 是 128x128, qh = vh//3
import numpy as np

def bf(name):
    u = np.fromfile(name, dtype='<u2')
    return (u.astype('<u4') << np.uint32(16)).view('<f4').ravel()

def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b)), 1e-30))

qc = bf('gdn_q_0.bin').reshape(16, 128)    # [16, 128]
kc = bf('gdn_k_0.bin').reshape(16, 128)
vc = bf('gdn_v_0.bin').reshape(48, 128)    # [48, 128]
g  = np.fromfile('gdn_g_0.bin', dtype='<f4')
beta = np.fromfile('gdn_beta_0.bin', dtype='<f4')
o_eng = bf('gdn_o_0.bin').reshape(48, 128) # [48, 128]
state = np.fromfile('gdn_state_in_0.bin', dtype='<f4')

print('shapes: qc', qc.shape, 'vc', vc.shape, 'g', g.shape, 'state', state.shape, 'o_eng', o_eng.shape)
print('state 布局候选: 48*128*128 =', 48*128*128, 'state numel =', state.size)
# state 是 [128,128,48]? 先看是否 nnz: decode 步 1 读 state = prefill 更新后的 state
# 重新组织: state 按 (Hv=48, D=128, D=128)? 或 (D, D, Hv)?
# gated_delta_net 里 recurrent_state_in 的语义: state[head][d][d']
# gdn_state_in.bin 是 u16 (15xx 行 prefill 用 uint16)，但 verify 段 1530 用 float!
# 看 verify 段 1530: std::vector<float> rec_buf(rec_n); 是 FLOAT
print('state[:5]:', state[:5])
print('state 非零:', (state != 0).sum(), '/', state.size)

Dd, Hv = 128, 48
def l2norm(xm): return xm / np.sqrt((xm*xm).sum(axis=-1, keepdims=True) + 1e-6)
kn = l2norm(kc.astype(np.float64))
qn = l2norm(qc.astype(np.float64))
scale = 1.0/np.sqrt(Dd)

# 尝试布局: state reshaped (Hv, Dd, Dd) vs (Dd, Dd, Hv)
for name, shp in [('(48,128,128)', (48,128,128)), ('(128,128,48)', (128,128,48))]:
    st = state.reshape(shp)
    o_cpu = np.zeros((Hv, Dd), np.float64)
    for vh in range(Hv):
        qh = vh // 3
        if name == '(48,128,128)':
            S = st[vh].astype(np.float64)
        else:
            S = st[:, :, vh].astype(np.float64)
        # decode: o = S^T @ qn[qh] * scale  (S^T 因为 state 是 h x d, 输出 = state^T q)
        # 但 gated_delta_net 的公式: o = state @ qn * scale, state 形状 [d, d]?
        o_cpu[vh] = (S.T @ qn[qh]).astype(np.float64) * scale
    c = cos(o_cpu, o_eng)
    print(f'layout {name}: o cos = {c:.5f}')