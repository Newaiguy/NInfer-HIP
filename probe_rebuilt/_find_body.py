import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'D:\ninfer-hip-migrate\probe_rebuilt\_d1w.txt'
for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
    s = l.rstrip()
    if any(k in s for k in ['if constexpr (KInt8)', 'return;', '#endif', '#ifdef NINFER_HW_WMMMA',
                            'if (warp == 0)', 'if (active)', 'slot_ok', '} else', 'end of KInt8',
                            'nvm8_hw', 'for (int kb', 'first_tile', 'key_blocks']):
        print(i, s[:120])