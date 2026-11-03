# 找出 layer13 所有 iq1_m 权重
import struct, numpy as np, json
ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
binds = hdr['bindings']
objmap = {o['id']: o for o in hdr['objects']}
# scan all layer13 bindings
for bk, v in sorted(binds.items()):
    if bk.startswith('text/layers/13/'):
        fmts = []
        if 'parts' in v:
            for p in v['parts']:
                o = objmap[p['object']]
                fmts.append((o['format'], o['shape']))
        else:
            o = objmap[v['object']]
            fmts.append((o['format'], o['shape']))
        print(bk.replace('text/layers/13/',''), fmts)
