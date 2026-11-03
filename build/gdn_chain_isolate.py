# decode s1 gdn_mix 全链 CPU 复算（不跳过 conv），对比引擎 gdn tag 输出。
# 输入: gdn-in x (layer_all7) -> input_norm -> proj(q/k/v/z) -> conv(conv_state_in) -> 
#       GDN scan(state_in) -> gated_rmsnorm -> o_proj -> +x
# 目标: 找出 CPU vs 引擎第一个分叉的环节.
import numpy as np, struct, sys, os

exec(open('layer_bisect.py').read().split('if __name__')[0])

D = open('layer_all7.bin','rb').read()
def get_all(tag, l):
    pos = 0; out = []
    while pos+72 <= len(D):
        h2 = struct.unpack('<18i', D[pos:pos+72]); d, ll, tt = h2[15], h2[16], h2[17]
        t2 = D[pos:pos+15].split(b'\0')[0].decode('ascii','replace')
        if t2 == tag and ll == l:
            u = np.frombuffer(D[pos+72:pos+72+d*tt*2], dtype='<u2').astype('<u4')
            out.append((u << np.uint32(16)).view('<f4').reshape(tt, d))
        pos += 72 + d*tt*2
    return out

def bf(name):
    u = np.fromfile(name, dtype='<u2').reshape(-1)
    return (u.astype('<u4') << np.uint32(16)).view('<f4')
def fl(name):
    return np.fromfile(name, dtype='<f4')
def cos(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30))
def silu(x): return x/(1+np.exp(-x))

layer=0; gidx=0; s=1; k=5120
x1 = get_all('gdn-in', layer)[s][0].astype(np.float32)   # decode s1 输入
eng_gdn = get_all('gdn', layer)[s][0].astype(np.float32)

# 1) input_norm -> h
in_off, in_sh, _ = obj_of(f'text/layers/{layer}/input_norm')
inw = read_bf16_obj(in_off, k)
inv = 1.0/np.sqrt(np.mean(x1.astype(np.float64)**2) + 1e-6)
h_cpu = (x1.astype(np.float32) * float(inv) * (inw + 1.0)).astype(np.float32)
h_eng = bf(f'gdn_h_0_s{s}.bin')
print(f'step1: h (norm_control) cos={cos(h_cpu, h_eng):.5f}')

# 2) proj q/k/v/z
def proj(bk, rows):
    off, sh, fmt = obj_of(bk)
    return matmul_quant(off, rows, k, fmt, h_cpu)
q = proj(f'text/layers/{layer}/gdn/query', 2048)
kk = proj(f'text/layers/{layer}/gdn/key', 2048)
v = proj(f'text/layers/{layer}/gdn/value', 6144)
z = proj(f'text/layers/{layer}/gdn/z', 6144)
qkv = np.concatenate([q, kk, v])
print(f'step2: |qkv|={np.linalg.norm(qkv):.2f} (engine gdn_q norm={np.linalg.norm(bf(f"gdn_q_0_s{s}.bin")):.2f})')

# 3) conv: out = silu(w0h0 + w1h1 + w2h2 + w3*qkv)
conv_off, conv_sh, _ = obj_of(f'text/layers/{layer}/gdn/convolution')
cu = np.frombuffer(data[HDR+conv_off:HDR+conv_off+4*10240*2], dtype='<u2').astype('<u4')
W = (cu << np.uint32(16)).view('<f4').reshape(4, 10240)
cs = bf(f'conv_state_in_0_s{s}.bin').reshape(10240, 3)
conv_out = silu(W[0]*cs[:,0] + W[1]*cs[:,1] + W[2]*cs[:,2] + W[3]*qkv).astype(np.float32)
qe = bf(f'gdn_q_0_s{s}.bin'); ke = bf(f'gdn_k_0_s{s}.bin'); ve = bf(f'gdn_v_0_s{s}.bin')
eng_qkv = np.concatenate([qe, ke, ve])
print(f'step3: conv out cos={cos(conv_out, eng_qkv):.5f}  |cpu|={np.linalg.norm(conv_out):.2f} |eng|={np.linalg.norm(eng_qkv):.2f}')
print(f'       q part: cos={cos(conv_out[:2048], qe):.5f}')
print(f'       z: cpu norm={np.linalg.norm(z):.2f} eng norm={np.linalg.norm(bf(f"gdn_z_0_s{s}.bin")):.2f}')