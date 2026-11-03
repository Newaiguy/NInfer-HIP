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
        if 'ternary_ksplit_partial_buffer' in t:
            print('FOUND', os.path.relpath(p, root))
            for i, l in enumerate(t.splitlines(), 1):
                if 'ternary_ksplit_partial_buffer' in l:
                    print(f'  {i}: {l.strip()[:120]}')