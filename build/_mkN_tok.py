import sys
src = r'D:/ninfer-hip-migrate/tasks_long.txt'
raw = open(src,'rb').read().decode('utf-8', errors='replace')
lines = raw.split('\n')
header = lines[0]
body_lines = [l for l in lines[1:] if not l.lstrip().startswith('#')]
body = '\n'.join(body_lines)
# 31483 tokens for the whole body+header; bytes/token measured on this corpus
import os
src_bytes = len(open(src,'rb').read())
bt = src_bytes/31483.0
for n in [int(x) for x in sys.argv[1:]]:
    target = int(n*bt)
    out = header + '\n'
    while len(out.encode('utf-8')) < target:
        out += body + '\n'
    b = out.encode('utf-8')[:target]
    while True:
        try:
            b.decode('utf-8'); break
        except UnicodeDecodeError:
            b = b[:-1]
    p = 'D:/ninfer-hip-migrate/tasks_%dtok.txt' % n
    open(p,'wb').write(b)
    print(n, p, len(b))
