# 决定性实验：从 conv_state s2 提取 engine 的 RAW qkv 投影 p（publish 第 3 列），
# 与 CPU GGUF 反量化投影对比，区分"投影行排列"vs"conv 权重排列"vs"量化噪声"。
# engine publish: state[base+row]=s1, [base+channels+row]=s2, [base+2*channels+row]=p
# 所以 s2 读到的 state 第3列 = step1 的 engine raw 投影。
import numpy as np, struct, sys

exec(open('layer_bisect.py').read().split('if __name__')[0])

def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1)
    return (u.astype('<u4') << np.uint32(16)).view('<f4')
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))

layer=0; s=1; k=5120

cs1 = bf(f'conv_state_in_0_s{s}.bin').reshape(10240,3)
cs2 = bf(f'conv_state_in_0_s{s+1}.bin').reshape(10240,3)

# sanity: publish 写 (s1,s2,p) -> s2 前两列应该 == s1 后两列
print(f'sanity s2[:,0] vs s1[:,1]: cos={cos(cs2[:,0], cs1[:,1]):.6f}')
print(f'sanity s2[:,1] vs s1[:,2]: cos={cos(cs2[:,1], cs1[:,2]):.6f}')
print(f'sanity s1[:,2] vs s1[:,0]: cos={cos(cs1[:,2], cs1[:,0]):.6f} (should NOT be 1.0)')

p_eng = cs2[:,2].astype(np.float32)   # engine raw qkv 投影 [10240]

# CPU: 用 engine 的 h dump 作为输入（已证 cos=1.0 与 norm_control 一致），避免引入 CPU norm 误差
h_eng = bf(f'gdn_h_0_s{s}.bin').astype(np.float32)
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, k, fmt, h_eng)
q_cpu = proj(f'text/layers/{layer}/gdn/query', 2048)
kk_cpu = proj(f'text/layers/{layer}/gdn/key', 2048)
v_cpu = proj(f'text/layers/{layer}/gdn/value', 6144)
p_cpu = np.concatenate([q_cpu, kk_cpu, v_cpu])

# 对比
print(f'\n||p_eng||={np.linalg.norm(p_eng):.3f}  ||p_cpu||={np.linalg.norm(p_cpu):.3f}')
print(f'p cos(eng, cpu) = {cos(p_eng, p_cpu):.6f}')
for seg,(a,b,nm) in enumerate([(0,2048,'q'),(2048,4096,'k'),(4096,10240,'v')]):
    print(f'  {nm}: cos={cos(p_eng[a:b], p_cpu[a:b]):.6f}')

se = np.sort(p_eng); sc = np.sort(p_cpu)
print(f'sorted set: max|eng-cpu|={np.max(np.abs(se-sc)):.5f}  cos={cos(se,sc):.6f}')

exact = np.mean(np.abs(p_eng - p_cpu) < 1e-3)
print(f'elementwise |d|<1e-3 ratio={exact*100:.2f}%  |d|max={np.max(np.abs(p_eng-p_cpu)):.4f}')

# 若 set 相同但位置不同 -> 行排列。用 argmin 找逐元素映射
dst = np.zeros(10240, np.int32)
for i in range(10240):
    dst[i] = int(np.argmin(np.abs(p_cpu - p_eng[i])))
uniq = len(set(dst.tolist()))
print(f'\nmapping: {uniq}/10240 unique targets (100% = clean permutation)')
# 块状检查：每 128 通道一个块，块内映射是否一致
blocked = 0
for b0 in range(10240//128):
    blk = dst[b0*128:(b0+1)*128]
    if len(set(blk.tolist()))==1: blocked += 1
print(f'128-blocks with uniform mapping: {blocked}/{10240//128}')
for b0 in range(16):
    blk = dst[b0*128:(b0+1)*128]
    print(f'  q head {b0}: map->{sorted(set(blk.tolist()))}')