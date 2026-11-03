import sys
src = sys.argv[1]
tail = sys.argv[2]
out = sys.argv[3]
raw = open(src,'rb').read().decode('utf-8',errors='replace')
lines = raw.split('\n')
header = lines[0]
body = '\n'.join(lines[1:])
# cut to the last completed line-ish boundary
body = body.rstrip()
body = body[:body.rfind('\n')]
txt = header + '\n' + body + '\n\n' + tail + '\n'
open(out,'wb').write(txt.encode('utf-8'))
print(out, len(txt.encode('utf-8')))
