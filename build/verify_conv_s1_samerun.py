# decode s1 GDN conv 链同 run 自洽验证 (15:44 run)
# h(gdn_h_0_s1) -> qkv 投影 -> conv(state_in_0_s1 + p_new) -> 对比引擎 gdn_q/k/v_0_s1
# 关键: 全部 dump 来自同一 run, 若 cos≈1 则 conv+state 自洽; 若 cos≈0 则引擎 decode conv 链有 bug
import numpy as np, os
exec(open('layer_bisect.py').read().split('if __name__')[0])
silu = lambda x: x/(1+np.exp(-x))
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def bf16(n, shp=None):
    u = np.fromfile(n, dtype='<u2').astype('<u4')
    f = (u << np.uint32(16)).view('<f4')
    return f.reshape(*shp) if shp else f
def deqmat(bk, rows):
    off, sh, fmt = obj_of(bk); bpb = BB[fmt]; deqfn = DEQF[fmt]
    nblk = sh[1]//256; rb = nblk*bpb
    M = np.zeros((rows, sh[1]), np.float32)
    for r in range(rows):
        base = HDR + off + r*rb
        M[r] = np.concatenate([deqfn(data[base+bb*bpb:base+(bb+1)*bpb]) for bb in range(nblk)])
    return M

gidx, step = 0, 1
h = bf16('gdn_h_%d_s%d.bin' % (gidx, step), (1, 5120)).astype(np.float32)
st = bf16('conv_state_in_%d_s%d.bin' % (gidx, step), (10240, 3)).astype(np.float32)
qW = deqmat('text/layers/0/gdn/query', 2048)
kW = deqmat('text/layers/0/gdn/key', 2048)
vW = deqmat('text/layers/0/gdn/value', 6144)
conv_off, conv_sh, _ = obj_of('text/layers/0/gdn/convolution')
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+conv_sh[0]*conv_sh[1]*2], dtype='<u2').astype('<u4')
Wc = (cu << np.uint32(16)).view('<f4').reshape(conv_sh)

p = np.concatenate([h@qW.T, h@kW.T, h@vW.T], axis=1)[0]  # [10240]
out = silu(st[:,0]*Wc[0] + st[:,1]*Wc[1] + st[:,2]*Wc[2] + p*Wc[3])
q_cpu, k_cpu, v_cpu = out[:2048], out[2048:4096], out[4096:]
for name, cpu, dim in [('q', q_cpu, 2048), ('k', k_cpu, 2048), ('v', v_cpu, 6144)]:
    eng = bf16('gdn_%s_%d_s%d.bin' % (name, gidx, step))
    print('%s: cos=%.6f  (cpu %.2f eng %.2f)  %s' % (name, cos(cpu, eng), np.linalg.norm(cpu), np.linalg.norm(eng), 'OK' if cos(cpu,eng)>0.999 else '**FAIL**'))
print('h norm=%.2f  st cols=%.1f %.1f %.1f' % (np.linalg.norm(h), np.linalg.norm(st[:,0]), np.linalg.norm(st[:,1]), np.linalg.norm(st[:,2])))