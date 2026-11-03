import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
lines = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh', encoding='utf-8', errors='replace').read().splitlines()
depth = 0
for i in range(348, 640):
    s = lines[i]
    stripped = s.rstrip()
    if ('__syncthreads' in stripped) or ('for (int kb' in stripped) or ('----' in stripped):
        print(i + 1, ('  ' * depth) + stripped[:90])
    d = s.count('{') - s.count('}')
    if d:
        depth += d
    # crude: track depth back to 20 levels max