import glob, os, struct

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
        cls = d[off+16]
        out.append((name, sec, cls))
    return out

br = symbols(r"D:\ninfer-hip-migrate\build_nordc\_lib_members\ops_linear_gguf_ggml_bridge.cu.o")
gl = symbols(r"D:\ninfer-hip-migrate\build_nordc\_lib_members\ops_linear_gguf_gguf_linear.cpp.obj")
print("=== DEF in bridge (gather_columns):")
for name, sec, cls in br:
    if "gather_columns" in name:
        print(f"  sec={sec} cls={cls} {name}")
print("=== REF in gguf_linear (gather_columns):")
for name, sec, cls in gl:
    if "gather_columns" in name:
        print(f"  sec={sec} cls={cls} {name}")
