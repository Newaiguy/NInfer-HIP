import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

p = r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemv.cuh'
print('exists:', os.path.exists(p))
data = open(p, 'rb').read()
print('file size:', len(data))
text = data.decode('utf-8', 'replace')
print('text len:', len(text))
for kw in ['ksplit', 'v9_pipe', 'smem_v9', 'gemv_v9', '20480', 'NINFER_GEMV']:
    cnt = text.count(kw)
    print(kw, '->', cnt)

# also print last 40 lines to see what kernels are at the end
lines = text.splitlines()
print('total lines:', len(lines))
print('--- last 60 lines ---')
for i, l in enumerate(lines[-60:], len(lines)-59):
    print(i, l[:120])
