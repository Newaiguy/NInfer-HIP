"""CPU 参考 layer0 GDN conv1d (qkv -> silu(conv) split qc/kc/vc)."""
import struct, numpy as np
HDR=249856
data=open(r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer','rb').read()
# conv weight [4,10240] bf16 off 4234789120
u=np.frombuffer(data[HDR+4234789120:HDR+4234789120+81920],dtype='<u2').astype('<u4')
W=(u<<np.uint32(16)).view('<f4').reshape(4,10240)  # [r][c]
# qkv [10240,13]
qkv_u=np.frombuffer(open('build/gdn_qkv.bin','rb').read(),dtype='<u2').astype('<u4')
qkv=(qkv_u<<np.uint32(16)).view('<f4').reshape(13,10240)  # [t][c]
def silu(x): return x/(1+np.exp(-x))
T=13; C=10240
# conv: out[t][c] = silu(sum_r W[r][c]*x[t-r])  (t-r<0 -> 0, 无 history)
out=np.zeros((T,C),np.float32)
for t in range(T):
    for r in range(4):
        if t-r>=0:
            out[t]+=W[r]*qkv[t-r]
out=silu(out)
# 引擎 qc/kc/vc 未 dump —— 先只算, 稍后加 dump 对拍
np.save('build/conv_cpu_out.npy', out)
print('conv cpu out: |max|=%.4f' % np.abs(out).max())
print('conv cpu t0[0:6]=', np.round(out[0][:6],4))
print('conv cpu t12[0:6]=', np.round(out[12][:6],4))
# 检查 qc (行0-2048) 与 kc/vc
print('qc(t12) absmax=%.4f kc(t12)=%.4f vc(t12)=%.4f' % (np.abs(out[12][:2048]).max(), np.abs(out[12][2048:4096]).max(), np.abs(out[12][4096:]).max()))
