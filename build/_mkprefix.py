# -*- coding: utf-8 -*-
import io, os
src = r'D:\ninfer-hip-migrate\tasks_128k.txt'
raw = open(src, 'rb').read().decode('utf-8')
lines = raw.split('\n')
body = '\n'.join(lines[1:])   # drop ###ID line
print('total chars', len(raw), 'body', len(body))
for frac, name in ((0.86, 'tasks_128k_86.txt'), (0.72, 'tasks_128k_72.txt')):
    cut = int(len(body) * frac)
    # cut at newline boundary
    nl = body.find('\n', cut)
    if nl < 0: nl = cut
    txt = body[:nl]
    # drop lines starting with '#'
    keep = [l for l in txt.split('\n') if not l.startswith('#')]
    out = '###ID ' + name.replace('.txt','').replace('tasks_','') + '\n' + '\n'.join(keep)
    p = os.path.join(r'D:\ninfer-hip-migrate', name)
    open(p, 'wb').write(out.encode('utf-8'))
    print(name, 'chars', len(out))
