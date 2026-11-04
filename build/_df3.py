
import difflib, io, sys, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R6 = r'D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r6\src\infer'
CUR = r'D:\ninfer-hip-migrate\ninfer\src'
for rel in ['ops/linear/gguf/ggml_bridge.h', 'ops/linear_attention/gated_delta_net/recurrent.cuh']:
    a = os.path.join(R6, rel.replace('/', os.sep))
    b = os.path.join(CUR, rel.replace('/', os.sep))
    ta = open(a, encoding='utf-8', errors='replace').read().splitlines()
    tb = open(b, encoding='utf-8', errors='replace').read().splitlines()
    d = list(difflib.unified_diff(ta, tb, fromfile='r6', tofile='cur', lineterm='', n=2))
    print('#####', rel, 'difflines=', len(d))
    for line in d[:60]: print(line)
    print()
