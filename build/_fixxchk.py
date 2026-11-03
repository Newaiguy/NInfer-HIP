import io
p = r"D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp"
raw = open(p, "rb").read().decode("utf-8")
lines = raw.split(chr(10))
out = []
i = 0
pending = False
fixed = 0
while i < len(lines):
    ln = lines[i]
    st = ln.strip()
    tail = ln.rstrip()
    if (tail.endswith('|ref|max=%g') or tail.endswith('bad_heads=%d')) and i + 1 < len(lines) and lines[i+1].strip() == '", xc_calls,':
        out.append(tail + '%c", xc_calls,')
        pending = True
        fixed += 1
        i += 2
        continue
    if pending and st.endswith(');'):
        out.append(ln.replace(');', ', 10);'))
        pending = False
        i += 1
        continue
    pending = False
    out.append(ln)
    i += 1
open(p, "wb").write(chr(10).join(out).encode("utf-8"))
print("fixed", fixed)