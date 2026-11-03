import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\program\speculative\mtp.cpp'
t = open(p, encoding='utf-8', errors='replace').read()
lines = t.splitlines()
print('--- mtp.cpp head (comment) ---')
for i in range(min(60, len(lines))):
    print(lines[i].rstrip()[:130])