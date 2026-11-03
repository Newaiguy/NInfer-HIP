import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\probe_rebuilt\_d1l.txt'
for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    s = l.rstrip()
    if any(k in s for k in ['smem', 'Smem', 'SMEM', 'kDecodeWmmaSmemBytes', '<<<', 'VtBytes', 'PsBytes', 'Int8Group64', 'splits']):
        print(i, s[:140])