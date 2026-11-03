
import json
p = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer.conversion.json'
d = json.load(open(p, encoding='utf-8'))
c = d['components']
print('component keys:', list(c.keys()))
for k,v in c.items():
    print(' ', k, '->', list(v.keys()) if isinstance(v,dict) else type(v))
print('objects count:', d.get('objects'))
print('payload_bytes:', d.get('payload_bytes'))
print('provenance:', json.dumps(d.get('provenance'))[:300])
