
import os, hashlib, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
rel = r'D:\ninfer-hip-migrate\releases'
cur = r'D:\ninfer-hip-migrate\ninfer'
def h(p):
    try:
        with open(p,'rb') as f: return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception: return 'ERR'
def index(root):
    m={}
    for dp,dn,fn in os.walk(root):
        for f in fn:
            m[os.path.relpath(os.path.join(dp,f), root).replace(os.sep,'/')]=h(os.path.join(dp,f))
    return m
def get(d): return index(os.path.join(rel,d,'src','infer'))
r5, r6 = get('ninfer-hip-0.1.0-pre-r5'), get('ninfer-hip-0.1.0-pre-r6')
c = index(cur)
# r6 vs current
diff = [k for k in c if k in r6 and c[k]!=r6[k]]
new  = [k for k in c if k not in r6]
print('current vs r6: changed=%d new=%d' % (len(diff),len(new)))
for k in sorted(diff): print('   ~',k)
for k in sorted(new)[:40]: print('   +',k)
cands=['models/qwen3_5/execution/draft.cpp','models/qwen3_5/program/decode.cpp','ops/linear/gguf/ggml_bridge.cu',
       'ops/linear/gguf/ggml_bridge_vec.cuh','ops/linear/q8/q8_ksplit_mma.cuh','ops/linear_attention/gated_delta_net/recurrent.cuh',
       'ops/linear_topk/linear_topk.cpp','ops/linear_topk/ternary.cu','ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh',
       'ops/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp','ops/linear/gguf/gguf_linear.cpp']
print('=== candidate presence r5/r6/current')
for k in cands:
    kk='src/'+k
    print('  %-70s r5=%s r6=%s cur=%s' % (k, r5.get(kk,'-'), r6.get(kk,'-'), c.get(kk,'-')))
