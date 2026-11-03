import struct, sys, os

# _pd layout (from launch.cu PDBG dump):
#   m(960f) l(960f) acc(960*256f) Vcode(12MiB) Kcode(12MiB) Vscale(2MiB) Kscale(2MiB) block_table(256*4B) pos+q(36108B)
MB = 1024*1024
m_b = 960*4
l_b = 960*4
acc_b = 960*256*4
hdr = m_b + l_b + acc_b
vcode_b = 12*MB
kcode_b = 12*MB
vscale_b = 2*MB
kscale_b = 2*MB
table_b = 256*4
posq_b = 36108
total = hdr + vcode_b + kcode_b + vscale_b + kscale_b + table_b + posq_b

regions = [
    ("m",       0,            m_b),
    ("l",       m_b,          l_b),
    ("acc",     m_b+l_b,      acc_b),
    ("Vcode",   hdr,          vcode_b),
    ("Kcode",   hdr+vcode_b,  kcode_b),
    ("Vscale",  hdr+vcode_b+kcode_b, vscale_b),
    ("Kscale",  hdr+vcode_b+kcode_b+vscale_b, kscale_b),
    ("table",   hdr+vcode_b+kcode_b+vscale_b+kscale_b, table_b),
    ("posq",    hdr+vcode_b+kcode_b+vscale_b+kscale_b+table_b, posq_b),
]

def ndiff_max(a, b, off, n):
    na = a[off:off+n]; nb = b[off:off+n]
    if len(na) != n or len(nb) != n:
        return None, None, len(na) if len(na)!=n else 0, len(nb)
    # byte-level ndiff + max float abs diff over first aligned floats
    nd = sum(1 for i in range(n) if na[i] != nb[i])
    mdiff = 0.0
    nf = n//4
    for i in range(nf):
        fa = struct.unpack_from('<f', a, off + i*4)[0]
        fb = struct.unpack_from('<f', b, off + i*4)[0]
        d = abs(fa-fb)
        if d > mdiff: mdiff = d
    return nd, mdiff, None, None

def main():
    fa = sys.argv[1]; fb = sys.argv[2]
    a = open(fa,'rb').read(); b = open(fb,'rb').read()
    print(f"{fa}: {len(a)} B   {fb}: {len(b)} B   (expected {total})")
    for name, off, n in regions:
        nd, mdiff, la, lb = ndiff_diff(a, b, off, n) if False else ndiff_max(a, b, off, n)
        if nd is None:
            print(f"  {name:9s} SIZE MISMATCH a={la} b={lb}")
            continue
        flag = "  <== EXPECTED 0" if name in ("Vcode","Kcode","Vscale","Kscale","table","posq") else ""
        print(f"  {name:9s} ndiff={nd:9d} maxflt={mdiff:9.6g}{flag}")

main()
