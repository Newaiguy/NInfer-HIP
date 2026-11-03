import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\mini_main.cpp'
t = open(p, encoding='utf-8', errors='replace').read()
print('mini_main.cpp size:', len(t))
for i, l in enumerate(t.splitlines(), 1):
    s = l.rstrip()
    if any(k in s for k in ['--spec', 'mtp', 'Mtp', 'MTP', 'dflash', 'Dflash', 'DFlash', 'draft', 'Draft']):
        print(i, s[:140])