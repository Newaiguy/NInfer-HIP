import os, hashlib
rel = r'D:\ninfer-hip-migrate\releases'
names = ['prompt_bf16_wmma.cuh','geometry.cuh','decode_t1_simt.cuh']
def sha(p):
    return hashlib.sha1(open(p,'rb').read()).hexdigest()[:12]
cur = {}
for n in names:
    for root, dirs, files in os.walk(r'D:\ninfer-hip-migrate\ninfer\src'):
        if n in files: cur[n] = sha(os.path.join(root,n))
print('CURRENT', cur)
for d in sorted(os.listdir(rel)):
    base = os.path.join(rel, d)
    found = {}
    for root, dirs, files in os.walk(base):
        for n in names:
            if n in files:
                found[n] = sha(os.path.join(root, n))
    print(d, found)
