# ROLLBACK: restore ALL RMSNorm-family weights (input_norm x64, post_attention_norm x64,
# final_norm, attention query_norm/key_norm x32) from the .bak (original) artifact.
# The engine's rmsnorm(unit_offset=true) adds +1.0, so the artifact must store (GGUF-1.0)
# for those; the +1.0 patch was a regression. gdn/norm (gated_rmsnorm, no offset) is
# already correct in both and is NOT touched. The z de-interleave patch is kept.
import struct, json, hashlib

BAK = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer.bak'
CUR = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
ART_HDR = 249856

def load_hdr(path):
    with open(path,'rb') as f:
        hd=f.read(32); jb=struct.unpack('<Q',hd[8:16])[0]; f.seek(32)
        return json.loads(f.read(jb))

hb = load_hdr(BAK); hc = load_hdr(CUR)
objs_b = {o['id']:o for o in hb['objects']}
objs_c = {o['id']:o for o in hc['objects']}
binds_c = hc['bindings']

targets = []
for name, v in binds_c.items():
    if 'parts' in v:
        continue
    if name == 'text/final_norm':
        ob = objs_b[v['object']]; oc = objs_c[v['object']]
        targets.append((name, ART_HDR+ob['offset'], ART_HDR+oc['offset'], ob['shape'][0]))
        continue
    if not name.startswith('text/layers/'):
        continue
    parts = name.split('/')
    if len(parts) == 5:
        cat, fld = parts[3], parts[4]
        if cat == 'attention' and fld in ('query_norm','key_norm'): pass
        elif cat in ('input_norm','post_attention_norm') and fld == 'weight': pass
        else: continue
    elif len(parts) == 4:
        cat = parts[3]
        if cat not in ('input_norm','post_attention_norm'): continue
    else:
        continue
    ob = objs_b[v['object']]
    oc = objs_c[v['object']]
    n = ob['shape'][0]
    targets.append((name, ART_HDR+ob['offset'], ART_HDR+oc['offset'], n))
print(f'{len(targets)} norm segments to roll back from BAK')

b = open(BAK,'rb'); c = open(CUR,'r+b')
restored = 0; skipped = 0
for name, off_b, off_c, n in targets:
    b.seek(off_b); raw_b = b.read(n*2)
    c.seek(off_c); raw_c = c.read(n*2)
    if raw_b == raw_c:
        skipped += 1
        continue
    c.seek(off_c); c.write(raw_b)
    restored += 1
print(f'rolled back {restored} segments, {skipped} already equal')
c.close(); b.close()
