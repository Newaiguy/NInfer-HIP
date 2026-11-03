
src = r'D:\ninfer-hip-migrate\tasks_long.txt'
raw = open(src,'rb').read().decode('utf-8', errors='replace')
lines = raw.split('\n')
header = lines[0]
body_lines = [l for l in lines[1:] if not l.lstrip().startswith('#')]
body = '\n'.join(body_lines)
print('header', header, 'body bytes', len(body.encode('utf-8')), 'hashlines stripped', len(lines)-1-len(body_lines))
target = 352000
out = header + '\n'
while len(out.encode('utf-8')) < target:
    out += body + '\n'
b = out.encode('utf-8')[:target]
while True:
    try:
        b.decode('utf-8'); break
    except UnicodeDecodeError:
        b = b[:-1]
open(r'D:\ninfer-hip-migrate\tasks_128k.txt','wb').write(b)
print('bytes', len(b))
