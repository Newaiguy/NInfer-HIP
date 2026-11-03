import struct, json, sys
path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(32)
magic = head[:8]
if magic != b"NINFER\x00\x03":
    print("MAGIC MISMATCH:", magic[:8]); sys.exit(1)
json_bytes = struct.unpack("<Q", head[8:16])[0]
art_id = head[16:32]
print("magic OK, id=", art_id.decode("utf-8","replace") if b"\x00" not in art_id else "(binary)", "json_len=", json_bytes)
f = open(path, "rb"); f.seek(32)
meta = json.loads(f.read(json_bytes))
pec = meta if isinstance(meta, dict) else {}
print("TOP KEYS:", list(pec.keys())[:60])
for key in ("components","files","objects","bindings","provenance","formats","resources"):
    if key in pec:
        v = pec[key]
        if isinstance(v, list): print("==", key, "len", len(v), "\n  ", json.dumps(v[0], ensure_ascii=False)[:400], "\n  ...", json.dumps(v[-1], ensure_ascii=False)[:200] if len(v)>1 else "")
        elif isinstance(v, dict): print("==", key, "->", json.dumps(v, ensure_ascii=False)[:600])
        else: print("==", key, "=", v)
