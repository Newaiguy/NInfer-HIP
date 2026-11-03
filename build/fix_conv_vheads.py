# Fix: artifact GDN conv weights have v-segment value-heads permuted.
# GGUF truth:  conv flat = [ch][tap] (ne0=4 tap fastest), per channel 4 taps.
# Artifact:     conv flat = [tap][ch], and within the v segment (ch 4096..10239 =
#              48 value heads x 128) the heads were stored permuted by
#              perm(h) = (h%3)*16 + h//3  (artifact head h holds GGUF head perm(h)).
# Fix: rewrite artifact v segment so artifact head h holds GGUF head h.
#      art_new[h] = art_old[inv(h)], inv(x) = (x%16)*3 + x//16.
import struct, json, sys, shutil

ART = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer'
BAK = ART + '.bak_conv_vheads'
ART_HDR = 249856

def invperm(x):
    return (x % 16) * 3 + x // 16

with open(ART, 'rb') as f:
    hd = f.read(32); jb = struct.unpack('<Q', hd[8:16])[0]; f.seek(32)
    hdr = json.loads(f.read(jb))
objs = {o['id']: o for o in hdr['objects']}
binds = hdr['bindings']

conv_objs = []
for name, v in binds.items():
    if '/gdn/convolution' not in name:
        continue
    o = objs[v['object']]
    conv_objs.append((name, o['offset'], o['shape']))
print('conv objects:', len(conv_objs))

shutil.copyfile(ART, BAK)
print('backup ->', BAK)

with open(ART, 'r+b') as f:
    for name, off, shape in conv_objs:
        n_bf16 = shape[0] * shape[1]  # 4*10240
        f.seek(ART_HDR + off)
        raw = f.read(n_bf16 * 2)
        import numpy as np
        u = np.frombuffer(raw, dtype='<u2').reshape(shape[0], shape[1]).copy()  # [tap, ch]
        # v segment: ch 4096..10239, heads of 128. Build new array to avoid
        # clobbering sources when invperm(h) < h.
        v_new = u[:, 4096:10240].copy()
        for h in range(48):
            src = invperm(h)
            v_new[:, h*128:(h+1)*128] = u[:, 4096 + src*128:4096 + (src+1)*128]
        u[:, 4096:10240] = v_new
        f.seek(ART_HDR + off)
        f.write(u.astype('<u2').tobytes())
print('patched all conv objects (v-segment heads restored to GGUF order)')
