
import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
cfg = meta['components']['text']['config']
def walk(o, pre=""):
    if isinstance(o, dict):
        for k,v in o.items():
            if 'rope' in k.lower() or 'yarn' in k.lower() or 'theta' in k.lower():
                print(pre+k, "=", json.dumps(v, ensure_ascii=False)[:200])
            walk(v, pre+k+".")
walk(cfg)
print("--- keys ---", list(cfg.keys())[:30])
