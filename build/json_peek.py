
import json, collections
d=json.load(open(r'D:\ninfer-hip-migrate\build\gguf_dir.json'))
print(type(d), list(d)[:5] if isinstance(d,dict) else len(d))
ts = d['tensors'] if isinstance(d,dict) and 'tensors' in d else d
print(len(ts)); print(json.dumps(ts[0])[:400])
