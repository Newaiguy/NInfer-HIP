# GDN state 跨步传递验证 (决定性):
# state_in(gidx, s{n+1}) == state_in(gidx, s{n}) 经 step_n 的 (q,k,v,alpha,beta) 更新后的末态
# 更新公式: st[vh] = alpha*st[vh] + beta*(v - alpha*st@kn)⊗kn   (kn = l2norm(k))
# 输入: gdn_q/k/v_{gidx}_s{step} (conv 后, [1,2048]/[1,2048]/[1,6144] bf16)
#       gdn_g/beta_{gidx}_s{step} (fp32, [48])
#       gdn_state_in_{gidx}_s{step} (fp32, [48,128,128])
import numpy as np

Dd, Hq, Hv = 128, 16, 48
def l2norm(xm): return xm / np.sqrt((xm * xm).sum(axis=-1, keepdims=True) + 1e-6)
def cos(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
def bf16(n):
    u = np.frombuffer(open(n, 'rb').read(), dtype='<u2').astype('<u4')
    return (u << np.uint32(16)).view('<f4')

def gdn_apply_step(gidx, step, st_in):
    q = bf16('gdn_q_%d_s%d.bin' % (gidx, step)).reshape(Hq, Dd).astype(np.float64)
    k = bf16('gdn_k_%d_s%d.bin' % (gidx, step)).reshape(Hq, Dd).astype(np.float64)
    v = bf16('gdn_v_%d_s%d.bin' % (gidx, step)).reshape(Hv, Dd).astype(np.float64)
    g = np.fromfile('gdn_g_%d_s%d.bin' % (gidx, step), dtype='<f4').astype(np.float64)
    bt = np.fromfile('gdn_beta_%d_s%d.bin' % (gidx, step), dtype='<f4').astype(np.float64)
    kn = l2norm(k)   # [Hq, Dd]
    st = st_in.copy()
    for vh in range(Hv):
        qh = vh // (Hv // Hq)
        alpha = float(np.exp(g[vh]))
        partial = st[vh] @ kn[qh]
        delta = bt[vh] * (v[vh] - alpha * partial)
        st[vh] = alpha * st[vh] + np.outer(delta, kn[qh])
    return st

print('GDN state 跨步传递验证 (state_in(s{n+1}) == state_in(s{n}) 更新末态):')
all_ok = True
checked = 0
for gidx in [0, 5, 20, 35, 47]:
    for n in [1, 2, 3, 4, 5, 6]:
        try:
            st_n = np.fromfile('gdn_state_in_%d_s%d.bin' % (gidx, n), dtype='<f4').reshape(48, 128, 128).astype(np.float64)
            st_n1 = np.fromfile('gdn_state_in_%d_s%d.bin' % (gidx, n + 1), dtype='<f4').reshape(48, 128, 128).astype(np.float64)
        except FileNotFoundError:
            continue
        # q/k/v dump 存在?
        try:
            st_pred = gdn_apply_step(gidx, n, st_n)
        except FileNotFoundError:
            continue
        c = cos(st_pred, st_n1)
        ratio = np.linalg.norm(st_pred) / (np.linalg.norm(st_n1) + 1e-30)
        ok = c > 0.9999
        if not ok: all_ok = False
        checked += 1
        print('gidx=%2d step%d->%d: cos=%.8f normratio=%.6f %s' % (gidx, n, n + 1, c, ratio, 'OK' if ok else '**FAIL**'))

print()
print('检查 %d 组, ' % checked, end='')
print('全部通过 ✅ GDN state 跨步传递正确' if all_ok else '存在失败 ❌ GDN state 跨步传递有 bug')