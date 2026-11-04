
import difflib, io, sys, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
REL = r'D:\ninfer-hip-migrate\releases'
CUR = r'D:\ninfer-hip-migrate\ninfer\src'
targets = ['ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp',
 'ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh',
 'ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh',
 'ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu',
 'ops/softmax_attention/dense/causal_cache/geometry.cuh',
 'models/qwen3_5/program/decode.cpp',
 'models/qwen3_5/execution/text.cpp',
 'models/qwen3_5/program/planning/startup.cpp',
 'core/arena.cu']
def walk_index(name):
    root = os.path.join(REL, name, 'src', 'infer')
    m = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            full = os.path.join(dp, f)
            m[os.path.relpath(full, root).replace(os.sep, '/')] = full
    return m
for d in os.listdir(REL):
    if not d.endswith('pre-r4'): continue
    m = walk_index(d)
    print('r4 files:', len(m))
    for t in targets:
        key = 'src/' + t
        a = m.get(key)
        b = os.path.join(CUR, t.replace('/', os.sep))
        if not a:
            print('MISSING', key); continue
        try:
            ta = open(a, encoding='utf-8', errors='replace').read().splitlines()
            tb = open(b, encoding='utf-8', errors='replace').read().splitlines()
        except Exception as e:
            print('OPENFAIL', key, e); continue
        d2 = [x for x in difflib.unified_diff(ta, tb, lineterm='', n=1)]
        hunks = sum(1 for x in d2 if x.startswith('@@'))
        print('== %s  lines r4=%d cur=%d  diffhunks=%d' % (t.split('/')[-1], len(ta), len(tb), hunks))
        shown = 0
        for x in d2:
            if x.startswith(('---','+++','@@')) : 
                if x.startswith('@@'): print('   ', x)
                continue
            print('   ', x[:150]); shown += 1
            if shown >= 14: print('    ...(truncated)'); break
