import struct, os
def symbols(path):
    d = open(path,"rb").read()
    ptr,n = struct.unpack_from("<II", d, 8)
    st = d[ptr+18*n:]
    out=[]
    for i in range(n):
        off = ptr+18*i
        raw = d[off:off+8]
        if raw[:4]==b"\0\0\0\0":
            so = struct.unpack_from("<I", raw, 4)[0]
            e = st.find(b"\0", so); nm = st[so:e].decode("utf8","replace")
        else:
            nm = raw.rstrip(b"\0").decode("utf8","replace")
        sec = struct.unpack_from("<h", d, off+12)[0]
        out.append((nm,sec))
    return out
p = r"D:/ninfer-hip-migrate/build_nordc/ops_linear_gguf_gguf_linear.cpp.obj"
print("size", os.path.getsize(p))
for nm,sec in symbols(p):
    if "gather_columns" in nm or "dequantize_rows" in nm:
        print(f"  sec={sec} {nm}")
