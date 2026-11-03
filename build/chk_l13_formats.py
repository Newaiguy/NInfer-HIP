# 查看 layer13 各权重格式 + 引擎输出，确认 IQ1_M
import struct, numpy as np, json, sys
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
HDR = 249856
data = open(ART, 'rb').read()
DUMP = 'D:/ninfer-hip-migrate/build/layer_l13.bin'
D = open(DUMP, 'rb').read()
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
def obj_of(bk):
    v = binds[bk]
    p = v['parts'][0]; o = objmap[p['object']]
    shape = o['shape']; fmt = o['format']
    row_elems = shape[1]
    start_row = p['range'][0] // row_elems
    nrows = (p['range'][1] - p['range'][0]) // row_elems
    bb = {'gguf_iq4_xs':136,'gguf_iq2_xs':74,'gguf_iq2_xxs':66,'gguf_iq2_s':82,
          'gguf_iq3_xxs':98,'gguf_iq3_s':110,'gguf_q4_k':144,'gguf_q2_k':84,
          'gguf_iq1_m':56,'gguf_iq1_s':50}[fmt]
    nblk = row_elems // 256
    return o['offset'] + p['range'][0]//row_elems//nblk*0 + start_row*nblk*bb, shape, fmt

for layer in range(12, 15):
    for bk in ['gdn/query','gdn/key','gdn/value','gdn/z','gdn/output','mlp/gate','mlp/up','mlp/down']:
        try:
            off,sh,fmt=obj_of(f'text/layers/{layer}/{bk}')
            print(f'layer{layer} {bk}: fmt={fmt} sh={sh}')
        except Exception as ex:
            print(f'layer{layer} {bk}: ERR {ex}')
    print()