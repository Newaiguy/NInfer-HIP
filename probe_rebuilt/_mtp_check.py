import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\program\speculative\mtp.cpp'
t = open(p, encoding='utf-8', errors='replace').read()
lines = t.splitlines()
print('mtp.cpp size:', len(t), 'lines:', len(lines))
# print key markers
for i, l in enumerate(lines, 1):
    s = l.rstrip()
    if any(k in s for k in ['TODO', 'FIXME', 'trap', 'not implemented', 'unsupported', 'return false', 'return true', 'MtpBackend', 'run(', 'verify', 'accept', 'round']):
        print(i, s[:120])