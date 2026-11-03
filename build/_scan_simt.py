import re, sys
src=open(r'D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh',encoding='utf-8').read()
lines=src.split(chr(10))
print('TOTAL', len(lines))
pat=re.compile(r'append|__syncthreads|forced_split|split ==|token_base|block_table|store_key_group|partner|launch_bounds|__global__|warp0|tid <|threadIdx')
for i,l in enumerate(lines,1):
    if pat.search(l):
        print(i, l[:180])
