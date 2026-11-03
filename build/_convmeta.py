import json
p = r'E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer.conversion.json'
d = json.load(open(p, encoding='utf-8'))
print("top-level keys:", list(d.keys())[:40])
for k in ("components", "provenance", "command", "argv", "recipe", "name", "sources", "tool", "version", "converter"):
    if k in d:
        v = d[k]
        s = json.dumps(v, ensure_ascii=False)
        print(k, "=", s[:600])
