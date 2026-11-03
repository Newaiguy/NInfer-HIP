
import struct, json
p = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
with open(p,'rb') as f:
    head = f.read(32); jl = struct.unpack('<Q', head[8:16])[0]
    meta = json.loads(f.read(jl))
objs = {o['id']: o for o in meta['objects']}
ids = ["weight/000895","weight/000896","weight/000897","weight/000898","weight/000899",
       "weight/000900","weight/000901","weight/000902","weight/000903","weight/000904","weight/000072","weight/000073"]
for i in ids:
    o = objs[i]
    print(i, "shape",o.get('shape'), "fmt",o.get('format'), "layout",o.get('layout'), "bytes",o.get('bytes'))
print()
# also text output_head for comparison
b = meta['bindings']
for name in ('text/output_head','text/token_embedding','text/layers/3/attention/query','text/layers/3/mlp/gate'):
    v = b.get(name)
    print(name, json.dumps(v, ensure_ascii=False)[:200])
    if v and 'object' in v:
        o = objs[v['object']]
        print("   ->", o.get('shape'), o.get('format'), o.get('layout'))
