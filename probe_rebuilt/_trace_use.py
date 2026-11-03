import sys, io, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemm.cu'
t = open(p, 'rb').read().decode('utf-8', 'replace')
for i, l in enumerate(t.splitlines(), 1):
    s = l.rstrip()
    if any(k in s for k in ['TernaryTrace', 'chrono', 'steady_clock', 'add(', 'elapsed', 'now()', 'report']):
        print(i, s[:130])