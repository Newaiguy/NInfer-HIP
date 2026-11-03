import sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\linear\ternary\ternary_rowsplit_gemm.cu', encoding='utf-8', errors='replace').read()
lines = t.splitlines()
# find function definitions and where each kernel is launched from
# print function signatures
for i, l in enumerate(lines, 1):
    s = l.rstrip()
    if re.match(r'\w[\w:<> ,*&]*\b(launch|dispatch|run|gemv|decode)[\w_]*\(', s) or 'void launch' in s or '::launch' in s:
        print('FN?', i, s[:110])
    if 'ternary_pq2_gemv_kernel<<<' in s or 'ternary_pq2_gemv_kernel <' in s:
        print('  LAUNCH SITE', i, s[:110])
    # print the surrounding lines of the launch site later