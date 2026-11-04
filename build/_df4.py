
import difflib, io, sys, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
REL = r'D:\ninfer-hip-migrate\releases'
names = [x for x in os.listdir(REL) if 'pre-r6' in x]
print('r6 dir name repr:', repr(names))
R6 = os.path.join(REL, names[0], 'src', 'infer')
CUR = r'D:\ninfer-hip-migrate\ninfer\src'
for rel in ['ops/linear/gguf/ggml_bridge.h', 'ops/linear_attention/gated_delta_net/recurrent.cuh']:
    a = os.path.join(R6, rel.replace('/', os.sep))
    b = os.path.join(CUR, rel.replace('/', os.sep))
    print('A exists', os.path.exists(a), 'repr', repr(a[-40:]))
    if not os.path.exists(a): continue
    ta = open(a, encoding='utf-8', errors='replace').read().splitlines()
    tb = open(b, encoding='utf-8', errors='replace').read().splitlines()
    d = list(difflib.unified_diff(ta, tb, fromfile='r6', tofile='cur', lineterm='', n=2))
    print('#####', rel, 'difflines=', len(d))
    for line in d[:55]: print(line)
    print()
