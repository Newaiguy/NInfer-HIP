p='D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh'
s=open(p,encoding='utf-8').read()
old='__launch_bounds__(decode_t1_simt_detail::kSimtThreads, (QRows <= 2 ? 4 : 2))'
new='__launch_bounds__(decode_t1_simt_detail::kSimtThreads, (QRows <= 2 ? 4 : 1))'
assert s.count(old)==1, s.count(old)
open(p,'w',encoding='utf-8',newline='').write(s.replace(old,new))
print('patched minblocks 2 -> 1 for QR>2')