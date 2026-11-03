import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemm.cu'
for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    if 'ternary_ksplit_partial_buffer' in l or 'gemv_ksplit' in l:
        print(i, l.rstrip()[:120])