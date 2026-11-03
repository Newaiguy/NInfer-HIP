# 决定性验证 2：官方 GGUFFile 反量化 ssm_out vs artifact gdn/output
# 判定我们转换的权重列序是否与官方 GGUF 一致（tiled 保持 / 已 untile）
import sys, numpy as np, struct, json
sys.path.insert(0, r'D:\ninfer-hip-migrate\build\q38\iamwavecut-ninfer-all\tools')
from convert.sources.gguf import GGUFFile, BLOCK_GEOMETRY, GGUF_FORMATS_BY_TYPE

GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
ART_HDR = 249856

gf = GGUFFile(GGUF)
print('tensors:', len(gf.tensors))
for name in ['blk.0.ssm_out.weight', 'blk.0.attn_qkv.weight']:
    t = gf.tensors.get(name)
    if t:
        print(name, 'shape', t.shape, 'type', t.type_name if hasattr(t, 'type_name') else t.type_id, 'off', t.offset)

# 官方 dequantize（走 BLOCK_GEOMETRY / gguf 格式解码）
def official_dequant_row(t, row):
    """用官方 GGUFFile 的解码路径反量化第 row 行"""
    fmt = GGUF_FORMATS_BY_TYPE.get(t.type_id)
    ncols = t.shape[0]
    blocks = ncols // fmt.elements
    if fmt.name == 'gguf_iq1_m':
        # 复用 layer_bisect 验证过的 deq（官方 block 布局与 GGUF 相同）
        lb = open(r'D:\ninfer-hip-migrate\build\layer_bisect.py').read().split('if __name__')[0]
        ns = {}
        exec(compile(lb, 'layer_bisect.py', 'exec'), ns)
        deq = ns['deq_iq1m_block']
        bbytes = 56
        raw = gf.tensor_bytes(t, row, 0, bbytes * blocks)
        return np.concatenate([deq(raw[i*bbytes:(i+1)*bbytes]) for i in range(blocks)])
    raise ValueError('unsupported %s' % fmt.name)

t = gf.tensors['blk.0.ssm_out.weight']
Grow = official_dequant_row(t, 0)
print('GGUF ssm_out row0 mean abs', np.abs(Grow).mean(), 'nan?', np.isnan(Grow).any())

# artifact gdn/output row0
a = open(ART, 'rb')
hd = a.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; a.seek(32)
hdr = json.loads(a.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']
lb = open(r'D:\ninfer-hip-migrate\build\layer_bisect.py').read().split('if __name__')[0]
ns = {}
exec(compile(lb, 'layer_bisect.py', 'exec'), ns)
DEQF, BB = ns['DEQF'], ns['BB']
v = binds['text/layers/0/gdn/output']
if 'parts' in v:
    p = v['parts'][0]; o = objs[p['object']]; start_row = p['range'][0] // o['shape'][1]
else:
    o = objs[v['object']]; start_row = 0
fmt_a = o['format']; ncols_a = o['shape'][1]
rb = (ncols_a // 256) * BB[fmt_a]
a.seek(ART_HDR + o['offset'] + start_row * rb)
raw = a.read(rb)
Wart = np.concatenate([DEQF[fmt_a](raw[i*BB[fmt_a]:(i+1)*BB[fmt_a]]) for i in range(ncols_a // 256)])
print('artifact:', fmt_a, o['shape'], 'row0 mean abs', np.abs(Wart).mean(), 'nan?', np.isnan(Wart).any())

# 官方 input_columns (tiled col c -> grouped idx)
GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_VALUE_HEADS = 128, 16, 48
per_key = GDN_VALUE_HEADS // GDN_KEY_HEADS  # 3
cols = np.arange(6144)
th, lane = cols // GDN_HEAD_DIM, cols % GDN_HEAD_DIM
gh = (th % GDN_KEY_HEADS) * per_key + th // GDN_KEY_HEADS
ic = gh * GDN_HEAD_DIM + lane

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

print('\n=== 列序判定 (row0) ===')
print('A) artifact 直接 == GGUF (tiled 保持):  cos =', cos(Wart, Grow))
print('B) artifact[input_columns] == GGUF (已 untile): cos =', cos(Wart[ic], Grow))
print('   if B >> A: artifact 已 untile 成 grouped, 引擎 direct 乘正确')
print('   if A >> B: artifact 保持 tiled, 引擎必须 input_columns 置换')
