import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
lines = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh', encoding='utf-8', errors='replace').read().splitlines()
depth = 0
for i in range(348, 620):
    s = lines[i]
    d = s.count('{') - s.count('}')
    if d != 0:
        print(i + 1, 'depth->', depth, s.rstrip()[:80])
    depth += d