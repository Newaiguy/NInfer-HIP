import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\probe_rebuilt\_d1w.txt'
for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    s = l.rstrip()
    if any(k in s for k in ['extern __shared__', '__shared__', 'q_s[', 'ps_w[', 'vt[', 'ktile', 'smem', 'ktile_s', 'KVtile']):
        print(i, s[:130])