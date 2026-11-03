import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
lines = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh', encoding='utf-8', errors='replace').read().splitlines()
# scan KInt8 body (239..~610) for q_s usage
for i in range(238, 620):
    s = lines[i].rstrip()
    if 'q_s' in s and 'q_s[' in s:
        print(i+1, s[:110])