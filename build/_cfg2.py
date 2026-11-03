
import json,io
d=json.load(io.open('E:/ninfer-models/qwen3_8_27b_gsq_iq3s.ninfer.conversion.json',encoding='utf-8'))
c=d['components']['text']['config']
for k,v in c.items():
    if k=='layer_types': continue
    print(k,'=',json.dumps(v,ensure_ascii=False)[:300])
