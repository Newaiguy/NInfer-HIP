import re
p='D:/ninfer-hip-migrate/build_nordc/ops_softmax_attention_dense_causal_cache_decode_t1_wmma_launch.cu.o'
b=open(p,'rb').read()
print('size',len(b))
print('has vgpr str:', b.find(b'vgpr_count'))
idx=b.find(b'causal_decode_t1_simt')
print('sym idx', idx)
for pat in [b'vgpr', b'VGPR', b'amdhsa']:
    print(pat, b.find(pat))
