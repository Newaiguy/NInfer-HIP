import struct, json, sys, subprocess, os
ART = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
def load_meta(path):
    with open(path, "rb") as f:
        head = f.read(32)
    assert head[:8] == b"NINFER\x00\x03", "bad magic"
    jl = struct.unpack("<Q", head[8:16])[0]
    f = open(path, "rb"); f.seek(32)
    return json.loads(f.read(jl))
def main():
    meta = load_meta(ART)
    comps = list(meta.get("components", {}).keys())
    print("components:", comps)
    prog = meta.get("provenance", {})
    print("recipe:", prog.get("recipe"), "| sources gguf:", (prog.get("sources",{}).get("gguf") or {}).get("path"))
    objs = meta.get("objects", [])
    print("objects:", len(objs))
    mtp = None
    for o in objs:
        if o.get("id", "").startswith("mtp/"):
            mtp = o; break
    print("first mtp object:", json.dumps(mtp, ensure_ascii=False)[:300] if mtp else None)
    if "mtp" not in comps:
        print("!! NO mtp component"); sys.exit(2)
    print("MTP COMPONENT PRESENT: OK")
if __name__ == "__main__":
    main()
