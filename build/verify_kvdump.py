
import struct, math, os
import numpy as np

D='D:/ninfer-hip-migrate/build/kvdump'
def rd(n):
    with open(os.path.join(D,n),'rb') as f: return f.read()

k = np.frombuffer(rd('k_0.bin'), dtype=np.uint16)
v = np.frombuffer(rd('v_0.bin'), dtype=np.uint16)
pos = np.frombuffer(rd('pos_0.bin'), dtype=np.int32)
tables = np.frombuffer(rd('tables_0.bin'), dtype=np.int32)
kpages = rd('kpages_0.bin')
vpages = rd('vpages_0.bin')
kscale = np.frombuffer(rd('kscale_0.bin'), dtype=np.uint16)
vscale = np.frombuffer(rd('vscale_0.bin'), dtype=np.uint16)

T, KVH, DIM, PAGE = 522, 4, 256, 64
print('T', T, 'first pos', pos[0], 'consecutive', bool(np.all(np.diff(pos)==1)), 'last', pos[-1])
print('table[0:12]', tables[:12])

def bf2f(h):
    return np.frombuffer(np.uint16(h).tobytes(), dtype=np.float32) if False else None
def bf16_to_float(x):
    u = np.uint32(x) << 16
    return u.view(np.float32)
def float_to_bf16(f):
    u = np.asarray(f, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return np.uint16((u + 0x7FFF + lsb) >> 16)
def f16_to_f(x):
    return np.float16(x).astype(np.float32)

def wht(a):
    x = a.astype(np.float32).copy()
    s = 1
    while s < 256:
        for i in range(0, 256, 2*s):
            for j in range(s):
                p = x[i+j]; q = x[i+j+s]
                x[i+j] = p+q; x[i+j+s] = p-q
        s <<= 1
    return x / 16.0

def nib_signed(n): return int(n ^ 8) - 8

# layout helper
def code_off(phys, head, d, po): return 128*(po + 64*(head + KVH*phys)) + d
def kscale_off(phys, head, g, po): return 2*(g + 4*(po + 64*(head + KVH*phys)))
def vscale_off(phys, head, g, po): return 2*(g + 8*(po + 64*(head + KVH*phys)))

bad_k = bad_v = bad_ks = bad_vs = 0
tot_k = tot_v = 0
maxdk = maxdv = 0
for t in range(T):
    p = int(pos[t]); logical = p >> 6; po = p & 63
    phys = int(tables[logical])
    for h in range(KVH):
        base = DIM*(h + KVH*t)
        krow = bf16_to_float(k[base:base+DIM]).astype(np.float32)
        krot = wht(krow)
        vrow = bf16_to_float(v[base:base+DIM]).astype(np.float32)
        # K groups of 64
        for g in range(4):
            seg = krot[g*64:(g+1)*64]
            amax = float(np.max(np.abs(seg)))
            sc = np.float16(amax/7.0) if amax > 0 else np.float16(0.0)
            scf = float(sc)
            inv = 1.0/scf if scf > 0 else 0.0
            got_sc = kscale[kscale_off(phys,h,g,po)//2]
            if int(got_sc) != int(sc.view(np.uint16)): bad_ks += 1
            exp = np.clip(np.rint(seg*inv), -7, 7).astype(int) if inv else np.zeros(64, int)
            for d in range(64):
                dd = g*64 + d
                byte = kpages[code_off(phys,h,0,po) + (dd >> 1)]
                nib = (byte >> 4) if (dd & 1) else (byte & 0x0f)
                tot_k += 1
                if nib_signed(nib) != int(exp[d]):
                    bad_k += 1
                    maxdk = max(maxdk, abs(nib_signed(nib) - int(exp[d])))
        for g in range(8):
            seg = vrow[g*32:(g+1)*32]
            amax = float(np.max(np.abs(seg)))
            sc = np.float16(amax/7.0) if amax > 0 else np.float16(0.0)
            scf = float(sc)
            inv = 1.0/scf if scf > 0 else 0.0
            got_sc = vscale[vscale_off(phys,h,g,po)//2]
            if int(got_sc) != int(sc.view(np.uint16)): bad_vs += 1
            exp = np.clip(np.rint(seg*inv), -7, 7).astype(int) if inv else np.zeros(32, int)
            for d in range(32):
                dd = g*32 + d
                byte = vpages[code_off(phys,h,0,po) + (dd >> 1)]
                nib = (byte >> 4) if (dd & 1) else (byte & 0x0f)
                tot_v += 1
                if nib_signed(nib) != int(exp[d]):
                    bad_v += 1
                    maxdv = max(maxdv, abs(nib_signed(nib) - int(exp[d])))

print('K code mismatch %d / %d (max |dcode|=%d)' % (bad_k, tot_k, maxdk))
print('V code mismatch %d / %d (max |dcode|=%d)' % (bad_v, tot_v, maxdv))
print('K scale mismatch %d / %d' % (bad_ks, T*KVH*4))
print('V scale mismatch %d / %d' % (bad_vs, T*KVH*8))
