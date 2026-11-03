import sys, io, re, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = r'D:\ninfer-hip-migrate\ninfer\src'
total = {}
for base, dn, files in os.walk(root):
    for fn in files:
        if not fn.endswith(('.cu', '.cuh', '.cpp')): continue
        p = os.path.join(base, fn)
        try:
            t = open(p, 'rb').read().decode('utf-8', 'replace')
        except Exception:
            continue
        n = len(re.findall(r'<<<', t))
        if n:
            total[os.path.relpath(p, root)] = n
for k in sorted(total, key=lambda x: -total[x])[:30]:
    print(f'{total[k]:4d}  {k}')
print('TOTAL', sum(total.values()))