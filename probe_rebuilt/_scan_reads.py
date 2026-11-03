import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh'
lines = open(p, encoding='utf-8', errors='replace').read().splitlines()
# KInt8 body: scan for global memory reads (cache_k/cache_v/cache_k_scale/cache_v_scale/block_table)
import re
for i in range(238, 560):  # KInt8 body region
    s = lines[i].rstrip()
    if any(k in s for k in ['cache_k', 'cache_v', 'block_table', 'cache_k_scale', 'cache_v_scale', 'physical_pages', 'q_codes_g', 'q_scale_g']):
        print(f'{i+1}: {s[:130]}')