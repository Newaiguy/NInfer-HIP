import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

p = r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemv.cuh'
text = open(p, 'rb').read().decode('utf-8', 'replace')
lines = text.splitlines()

for kw in ['ksplit', 'v9_pipe', 'smem_v9', 'NINFER_GEMV']:
    print('=' * 30, kw)
    for i, l in enumerate(lines, 1):
        if kw in l:
            print(i, l.rstrip()[:160])
