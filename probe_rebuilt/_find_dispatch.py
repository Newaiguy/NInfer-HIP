import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

roots = [
    r'D:\ninfer-hip-migrate\ninfer\src',
]
keys = ['NINFER_GEMV_KSPLIT', 'k_splits', 'ks_raw', '20480', 'getenv', 'partial']
import os
for base in roots:
    for dp, dn, files in os.walk(base):
        for fn in files:
            if not (fn.endswith('.cu') or fn.endswith('.cuh') or fn.endswith('.cpp')):
                continue
            p = os.path.join(dp, fn)
            try:
                text = open(p, 'rb').read().decode('utf-8', 'replace')
            except Exception:
                continue
            for kw in ['NINFER_GEMV_KSPLIT']:
                if kw in text:
                    print(p)
                    for i, l in enumerate(text.splitlines(), 1):
                        if kw in l or 'k_splits' in l or '20480' in l or 'ks_raw' in l:
                            print('   ', i, l.strip()[:150])