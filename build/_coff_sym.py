import glob, os, struct, sys

targets = ["quantize_vector_activation","vector_swiglu","quantize_matrix_activation",
           "gather_columns","dequantized_product","dequantize_rows"]

def symbols(path):
    d = open(path, "rb").read()
    if len(d) < 20: return []
    ptr, n = struct.unpack_from("<II", d, 8)
    if ptr == 0 or n == 0: return []
    strtab = d[ptr + 18*n:]
    out = []
    for i in range(n):
        off = ptr + 18*i
        raw = d[off:off+8]
        if raw[:4] == b"\0\0\0\0":
            so = struct.unpack_from("<I", raw, 4)[0]
            end = strtab.find(b"\0", so)
            name = strtab[so:end].decode("utf8","replace")
        else:
            name = raw.rstrip(b"\0").decode("utf8","replace")
        sec = struct.unpack_from("<h", d, off+12)[0]
        out.append((name, sec))
    return out

refs = {}
defs = {}
for p in sorted(glob.glob(r"D:\ninfer-hip-migrate\build_nordc\_lib_members\*")) + [r"D:\ninfer-hip-migrate\build_nordc\mini_main.obj"]:
    try:
        syms = symbols(p)
    except Exception as e:
        continue
    for name, sec in syms:
        for t in targets:
            if t in name:
                if sec == 0:
                    refs.setdefault(t, []).append(os.path.basename(p))
                else:
                    defs.setdefault(t, []).append(os.path.basename(p))
for t in targets:
    print(t)
    print("  DEF:", sorted(set(defs.get(t, [])))[:5] or "(none)")
    print("  REF:", sorted(set(refs.get(t, [])))[:5] or "(none)")
