import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh'
for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    s = l.rstrip()
    if any(k in s for k in ['NINFER_DECODE_PV_MARK', 'clock64', 'marker', 'PV_MARK', 'MULTISTEP']):
        print(i, s[:130])