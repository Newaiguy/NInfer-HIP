import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
for base, dn, files in os.walk(r'D:\ninfer-hip-migrate\ninfer\src'):
    for fn in files:
        if fn.endswith('.cpp') and 'decode' in fn.lower():
            print(os.path.join(base, fn))