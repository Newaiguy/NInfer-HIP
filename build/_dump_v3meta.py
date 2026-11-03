import struct, json, sys
path = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
MAGIC = b"NinferArtifactV3"
with open(path, "rb") as f:
    head = f.read(64)
if head[:len(MAGIC)] != MAGIC:
    print("MAGIC MISMATCH:", head[:16]); sys.exit(1)
json_bytes = struct.unpack("<Q", head[8:16])[0]
art_id = head[16:36]
print("magic OK, id=", art_id.decode("utf-8","replace"), "json_len=", json_bytes)
f = open(path, "rb")
f.seek(64)
meta = json.loads(f.read(json_bytes))
def walk(o, depth=0, path_=""):
    if isinstance(o, dict):
        for k,v in o.items():
            if k in ("components","objects","bindings","files","provenance","formats") or depth<=1:
                pass
    if isinstance(o, dict) and "components" in o:
        print("TOP KEYS:", list(o.keys()))
pec = meta if isinstance(meta, dict) else {}
print("TOP KEYS:", list(pec.keys())[:40])
for key in ("components","component","files","objects","bindings"):
    if key in pec:
        v = pec[key]
        if isinstance(v, list): print(key, "-> list len", len(v), "first:", json.dumps(v[0], ensure_ascii=False)[:300])
        else: print(key, "->", json.dumps(v, ensure_ascii=False)[:300])
