"""Read NINFER v3 manifest with the on-disk layout and dump use/aux structure."""
import json, struct, sys

path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(32)
    magic = head[0:7]
    version = head[7]
    (mlen,) = struct.unpack("<Q", head[8:16])
    aid = head[16:32].hex()
    manifest = json.loads(f.read(mlen).decode("utf-8"))
print("magic", magic, "version", version, "manifest_len", mlen, "aid", aid[:8])

uses = manifest.get("uses", {})
print("uses type:", type(uses).__name__)
if isinstance(uses, dict):
    print("uses entries:", len(uses))
    k0 = None
    for k in uses:
        if "mlp/gate" in k and "/0/" in k:
            k0 = k
            break
    if k0:
        print("sample:", k0)
        print(json.dumps(uses[k0], indent=1)[:1500])
    roles = {}
    for k, u in uses.items():
        for aux in u.get("auxiliaries", []):
            r = aux[0] if isinstance(aux, (list, tuple)) else str(aux)
            roles[r] = roles.get(r, 0) + 1
    print("aux roles:", roles)
elif isinstance(uses, list):
    print("uses list len:", len(uses))
    for u in uses[:2]:
        print(json.dumps(u, indent=1)[:800])

comp = manifest.get("components", {})
text = comp.get("text", {})
print("text keys:", list(text.keys()) if isinstance(text, dict) else type(text))
res = text.get("resources") if isinstance(text, dict) else None
if res:
    print("text resources:", res if isinstance(res, list) else list(res.keys())[:20] if isinstance(res, dict) else res)