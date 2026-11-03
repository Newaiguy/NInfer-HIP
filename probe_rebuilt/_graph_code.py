import sys, io, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\core\decode_graph.cpp'
t = open(p, 'rb').read().decode('utf-8', 'replace')
print('size:', len(t))
for i, l in enumerate(t.splitlines(), 1):
    s = l.rstrip()
    if any(k in s for k in ['capture', 'Capture', 'graph', 'Graph', 'streamBegin', 'beginCapture', 'instantiate', 'launch']):
        print(i, s[:130])