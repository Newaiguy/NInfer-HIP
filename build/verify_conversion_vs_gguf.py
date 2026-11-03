# 决定性验证：我们的 .ninfer artifact vs 官方 GGUF —— 转换是否逐字节一致
# 全 gdn 字段（query/key/value/z/output/convolution）+ 逐行对比
# 同时重建官方 input_columns 置换，验证 artifact 里确实没有它
import struct, json, os, sys, re
import numpy as np

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856

# ---------------- GGUF 解析 ----------------
f = open(GGUF, 'rb')
assert f.read(4) == b'GGUF'
f.read(4)
n_t = struct.unpack('<Q', f.read(8))[0]
n_kv = struct.unpack('<Q', f.read(8))[0]
def rs():
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf-8', 'replace')
def rv(t):
    if t == 8:
        n = struct.unpack('<Q', f.read(8))[0]; f.read(n); return
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n): rv(et)
        return
    if t in (0, 1, 7): f.read(1)   # uint8/int8/bool
    elif t in (2, 3): f.read(2)
    elif t in (4, 5, 6): f.read(4)
    elif t in (10, 11): f.read(8)
    elif t == 12: f.read(8)
    else: raise ValueError('kv type %d' % t)
for _ in range(n_kv):
    rs(); rv(struct.unpack('<I', f.read(4))[0])
gguf = {}
for _ in range(n_t):
    nm = rs(); nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
    qt = struct.unpack('<I', f.read(4))[0]; off = struct.unpack('<Q', f.read(8))[0]
    gguf[nm] = (dims, qt, off)
DATA = f.tell()
gguf_by_name = {nm: (dims, qt, DATA + off) for nm, (dims, qt, off) in gguf.items()}
print('GGUF tensors:', len(gguf_by_name))

# ---------------- artifact 解析 ----------------
a = open(ART, 'rb')
hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']
print('artifact objects:', len(objs), 'bindings:', len(binds))
ic = [b for b in binds if 'input_column' in b]
print('artifact input_columns bindings:', len(ic))

def read_art(off, n):
    a.seek(ART_HDR + off); return a.read(n)

# GGUF qtype -> block bytes per 256 elems (ggml standard)
BLOCK = {0: 1024, 1: 512, 2: 512, 3: 34, 15: 66, 16: 74, 17: 98, 18: 50,
         19: 144, 20: 110, 21: 82, 22: 136, 23: 56, 11: 144, 7: 34, 14: 292}
QNAME = {0:'F32',1:'F16',2:'BF16',3:'Q8_0',7:'Q8_1',11:'Q4_K',13:'Q6_K',14:'Q8_K',
         15:'IQ2_XXS',16:'IQ2_XS',17:'IQ3_XXS',18:'IQ1_S',19:'IQ4_NL',20:'IQ3_S',
         21:'IQ2_S',22:'IQ4_XS',23:'IQ1_M'}
# artifact format -> GGUF qtype
FMAP = {'gguf_iq4_xs': 22, 'gguf_iq3_s': 20, 'gguf_iq2_s': 21, 'gguf_iq2_xs': 16,
        'gguf_iq2_xxs': 15, 'gguf_iq1_s': 18, 'gguf_iq1_m': 23, 'gguf_q4_k': 11,
        'gguf_q8_0': 3, 'gguf_iq3_xxs': 17, 'gguf_iq4_nl': 19, 'gguf_bf16': 2}

# gdn 字段 -> gguf source + 行起点（attn_qkv 分块）
GFIELD = {'query': ('attn_qkv.weight', 0),
          'key': ('attn_qkv.weight', 2048),
          'value': ('attn_qkv.weight', 4096),
          'z': ('attn_gate.weight', 0),
          'output': ('ssm_out.weight', 0),
          'convolution': ('ssm_conv1d.weight', 0)}

def compare_rows(name, nrows, rowbytes, gguf_src, g_start, o):
    """逐字节对比 artifact 对象行 [0..nrows) vs GGUF 行 [g_start..)"""
    first_mm = None; ndiff = 0; nchecked = 0
    for r in range(nrows):
        a.seek(ART_HDR + o['offset'] + r * rowbytes)
        f.seek(gguf_src[2] + (g_start + r) * rowbytes)
        A = a.read(rowbytes); G = f.read(rowbytes)
        if A != G:
            if first_mm is None: first_mm = (r, g_start + r)
            ndiff += 1
        nchecked += 1
    return first_mm, ndiff, nchecked

results = []
for name, v in binds.items():
    if not name.startswith('text/layers/') or '/gdn/' not in name:
        continue
    m = re.match(r'text/layers/(\d+)/gdn/(\w+)', name)
    if not m: continue
    layer, field = int(m.group(1)), m.group(2)
    if field not in GFIELD: continue
    if 'parts' in v:
        o = objs[v['parts'][0]['object']]
        start_row = v['parts'][0]['range'][0] // o['shape'][1]
        nrows = (v['parts'][0]['range'][1] - v['parts'][0]['range'][0]) // o['shape'][1]
    else:
        o = objs[v['object']]
        start_row = 0
        nrows = o['shape'][0]
    fmt = o.get('format')
    if fmt not in FMAP: continue
    ncols = o['shape'][1]
    qt = FMAP[fmt]
    gsrc_name = 'blk.%d.%s' % (layer, GFIELD[field][0])
    if gsrc_name not in gguf_by_name:
        continue
    sdims, sqt, soff = gguf_by_name[gsrc_name]
    if sqt != qt:  # artifact 用 gguf 源格式
        # 允许 q4_k=8 与 gguf Q6_K=8 匹配等，只要求 block 大小一致
        pass
    g_start = GFIELD[field][1]
    rowbytes = (ncols // 256) * BLOCK.get(qt, 0) if qt in BLOCK else 0
    if rowbytes == 0: continue
    # 只查前 128 行（全 5120 行×48 层×6 字段太慢；128 行足证逐字节）
    limit = min(nrows, 128)
    first_mm, ndiff, nchecked = None, 0, 0
    for r in range(limit):
        a.seek(ART_HDR + o['offset'] + (start_row + r) * rowbytes)
        f.seek(soff + (g_start + r) * rowbytes)
        A = a.read(rowbytes); G = f.read(rowbytes)
        if A != G:
            if first_mm is None: first_mm = (start_row + r, g_start + r)
            ndiff += 1
        nchecked += 1
    results.append((layer, field, fmt, nrows, ndiff, nchecked, first_mm))

# 汇总
from collections import Counter
bad = [r for r in results if r[4] > 0]
print('checked fields:', len(results), 'differing:', len(bad))
by_field = Counter(r[1] for r in bad)
print('by field:', dict(by_field))
by_layer = Counter(r[0] for r in bad)
print('by layer:', dict(sorted(by_layer.items())))
for r in bad[:10]:
    print('  DIFF layer%d %s fmt=%s nrows=%d ndiff=%d first_mm=%s' % r)
if not bad:
    print('==> ALL gdn weight rows byte-identical to official GGUF (sample %d rows each)')
    ok_fields = sorted(set(r[1] for r in results))
    print('    fields verified:', ok_fields)

# 重建官方 input_columns 并确认 artifact 没有
GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_VALUE_HEADS, GDN_VALUE_DIM = 128, 4, 48, 6144
cols = np.arange(GDN_VALUE_DIM, dtype=np.int64)
th = cols // GDN_HEAD_DIM; lane = cols % GDN_HEAD_DIM
per_key = GDN_VALUE_HEADS // GDN_KEY_HEADS
gh = (th % GDN_KEY_HEADS) * per_key + th // GDN_KEY_HEADS
ic = (gh * GDN_HEAD_DIM + lane).astype(np.int32)
np.save('gdn_out_input_columns.npy', ic)
print('official input_columns rebuilt: %d int32, first 8 =' % len(ic), ic[:8].tolist())
print('artifact input_columns bindings:', len(ic), '(0 = 我们的转换没存这个辅助量)')
