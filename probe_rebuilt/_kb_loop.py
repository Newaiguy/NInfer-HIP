import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
lines = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh', encoding='utf-8', errors='replace').read().splitlines()
depth = 0
for i in range(348, 640):
    s = lines[i]
    if '__syncthreads' in s or 'for (int kb' in s or '// ----' in s or ('}' in s and '}' in s):
        d = s.count('{') - s.count('}')
        print(i + 1, ('  ' * depth) + s.rstrip()[:90])
        depth += d