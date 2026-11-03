import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

p = r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma_launch.cu'
text = open(p, 'rb').read().decode('utf-8', 'replace')
lines = text.splitlines()
print('lines:', len(lines))
for kw in ['splits', 'SPLITS', 'Int8Group64', 'INT8', 'capacity', 'capacity']:
    for i, l in enumerate(lines, 1):
        if kw in l:
            print(i, l.strip()[:150])