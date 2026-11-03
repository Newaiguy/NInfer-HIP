import os
p = r"E:\infer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
for q in [p, r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"]:
    try: print("OK", q, os.path.getsize(q))
    except Exception as e: print("MISS", q, type(e).__name__, e)
print("E exists", os.path.exists("E:\\"))
try:
    with open(p, "rb") as f: print("hdr", f.read(8))
except Exception as e: print("open EXC", e)
