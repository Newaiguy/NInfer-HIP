# 对比官方 GGUF ssm_out 与本地 artifact gdn/output 的列序
import sys, numpy as np, struct, json
sys.path.insert(0, r'S:\NLP自然语言\iamwavecut-ninfer-all')
from tools.convert.sources.gguf import GGUFFile, BLOCK_GEOMETRY

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
GGUF = r'S:\NLP自然语言\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf'
ART_HDR = 249856

# layer_bisect 的验证过反量化实现
import os
os.chdir(r'D:\ninfer-hip-migrate\build')
lb = open('layer_bisect.py').read().split('if __name__')[0]
ns = {}
exec(compile(lb, 'layer_bisect.py', 'exec'), ns)
DEQF, BB = ns['DEQF'], ns['BB']

gf = GGUFFile(GGUF)
t = gf.info('blk.0.ssm_out.weight')
print('GGUF shape', t.shape, 'qtype', t.type_id, t.type_name, 'nbytes', t.nbytes)
block_elems, block_bytes = BLOCK_GEOMETRY[t.type_id]
rowbytes = t.shape[1] // block_elems * block_bytes
raw = gf.tensor_bytes(t.name, 0, rowbytes)
Grow = np.concatenate([ns['deq_iq1m_block'](bytes(raw[i*block_bytes:(i+1)*block_bytes]))
                       for i in range(t.shape[1] // block_elems)])
print('GGUF row0 mean abs', np.abs(Grow).mean(), 'nan?', np.isnan(Grow).any())

# artifact
f = open(ART, 'rb')
hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
b = hdr['bindings']['text/layers/0/gdn/output']
if 'parts' in b:
    part = b['parts'][0]; o = objs[part['object']]; row = part['range'][0] // o['shape'][1]
else:
    o = objs[b['object']]; row = 0
fmt = o['format']; ncols = o['shape'][1]; bbytes = BB[fmt]
arowbytes = ncols // 256 * bbytes
f.seek(ART_HDR + o['offset'] + row * arowbytes)
araw = f.read(arowbytes)
Wart = np.concatenate([DEQF[fmt](araw[i*bbytes:(i+1)*bbytes]) for i in range(ncols//256)])
print('artifact', fmt, o['shape'], 'mean abs', np.abs(Wart).mean(), 'nan?', np.isnan(Wart).any())

# Official input_columns: tiled col c -> grouped activation index
HEAD_DIM, KEY_HEADS, VALUE_HEADS = 128, 16, 48
per_key = VALUE_HEADS // KEY_HEADS
cols = np.arange(VALUE_HEADS * HEAD_DIM)
tiled_head, lane = cols // HEAD_DIM, cols % HEAD_DIM
grouped_head = (tiled_head % KEY_HEADS) * per_key + tiled_head // KEY_HEADS
ic = grouped_head * HEAD_DIM + lane

def cos(x,y):
    return float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30))
print('A same column (tiled retained) cos:', cos(Wart, Grow))
print('B artifact permuted by input_columns cos:', cos(Wart[ic], Grow))
print('Expected: A>B means artifact remains tiled; B>A means artifact was untiled')
