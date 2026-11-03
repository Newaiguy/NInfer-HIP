import struct, json, sys
path = r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
MAGIC = b"NinferArtifactV3"
with open(path, "rb") as f:
    head = f.read(64)
if head[:len(MAGIC)] != MAGIC:
    print("MAGIC MISMATCH:", head[:16]); sys.exit(1)
json_bytes = struct.unpack("<Q", head[8:16])[0]
art_id = head[16:36]
print("magic OK, id=", art_id.decode("utf-8","replace"), "json_len=", json_bytes)
f = open(path, "rb"); f.seek(64)
meta = json.loads(f.read(json_bytes))
pec = meta if isinstance(meta, dict) else {}
print("TOP KEYS:", list(pec.keys())[:50])
for key in ("components","files","objects","bindings","provenance","formats"):
    if key in pec:
        v = pec[key]
        if isinstance(v, list): print("==", key, "len", len(v), "\n  ", json.dumps(v[0], ensure_ascii=False)[:400], "\n  ...", json.dumps(v[-1], ensure_ascii=False)[:200] if len(v)>1 else "")
        elif isinstance(v, dict): print("==", key, "->", json.dumps(v, ensure_ascii=False)[:500])
        else: print("==", key, "=", v)
