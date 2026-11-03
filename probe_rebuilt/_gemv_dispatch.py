import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemm.cu', encoding='utf-8', errors='replace').read()
print('total len:', len(t))
# every kernel launch <<<...>>>
for m in re.finditer(r'(\w+_kernel)(\s*)<<<', t):
    print('LAUNCH:', m.group(1))
# the dispatch conditions
for m in re.finditer(r'gemv_v9|gemv_ksplit|gemv_v8|gemv_v5|gemv_v4|gemv_dual|gemv_smem\b', t):
    print('DISPATCH:', m.group(0))