import sys
src, frac, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
data = open(src, 'rb').read().decode('utf-8')
n = int(len(data) * frac)
cut = data[:n]
nl = cut.rfind('\n')
if nl > 0:
    cut = cut[:nl]
lines = [l for l in cut.split('\n')]
body = '\n'.join(l for l in lines if not l.startswith('#'))
name = out.split('.')[0].replace('tasks_', '')
txt = '###ID ' + name + '\n' + body + '\n'
open(out, 'wb').write(txt.encode('utf-8'))
print(out, 'chars', len(txt))
