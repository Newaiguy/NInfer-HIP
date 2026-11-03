import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh'
lines = open(p, encoding='utf-8', errors='replace').read().splitlines()
for i, l in enumerate(lines, 1):
    s = l.rstrip()
    if any(k in s for k in ['if constexpr (KInt8)', 'NINFER_HW_WMMMA', 'per-warp', 'score[', 'online softmax', 'PV:', 'epilogue', 'return;', 'slot_ok', 'kb++', 'Fresh K/V', 'wmma_s8_hw_direct', 'q_codes_g', 'for (int kb']):
        print(f'{i}: {s[:110]}')