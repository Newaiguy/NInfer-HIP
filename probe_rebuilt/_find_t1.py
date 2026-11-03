import sys, io, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = r'D:\ninfer-hip-migrate\ninfer\src'
for base, dn, files in os.walk(root):
    for fn in files:
        if not fn.endswith(('.cu', '.cuh', '.cpp')): continue
        p = os.path.join(base, fn)
        try:
            t = open(p, 'rb').read().decode('utf-8', 'replace')
        except Exception:
            continue
        for i, l in enumerate(t.splitlines(), 1):
            if 'launch_ternary_gemm_t1' in l or 'launch_gemm' in l and 't1' in l:
                print(f'{os.path.relpath(p, root)}:{i}: {l.strip()[:120]}')