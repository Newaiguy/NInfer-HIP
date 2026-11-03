import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = r'D:\ninfer-hip-migrate\ninfer\src'
# find speculative backend implementations
for base, dn, files in os.walk(root):
    for fn in files:
        if not fn.endswith(('.cu', '.cuh', '.cpp', '.h')): continue
        if 'spec' in base.lower() or 'mtp' in fn.lower() or 'dflash' in fn.lower():
            p = os.path.join(base, fn)
            sz = os.path.getsize(p)
            print(f'{sz:>9}  {os.path.relpath(p, root)}')