import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\decode_t1_wmma.cuh', encoding='utf-8', errors='replace').read()
for kw in ['NINFER_ATTN_PROFILE', 'NINFER_FAKE_KV', 'NINFER_FAKE_WMMA', 'NINFER_K_TILE', 'skip_qstage', 'k_tile', 'B26', 'B24']:
    print(kw, t.count(kw))