import difflib
up = r"S:\NLP自然语言\iamwavecut-ninfer-all\src\models\qwen3_5\config.cpp"
ours = r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\config.cpp"
a = open(up, encoding='utf-8', errors='replace').read().splitlines()
b = open(ours, encoding='utf-8', errors='replace').read().splitlines()
print("up lines:", len(a), "ours lines:", len(b))
d = list(difflib.unified_diff(a, b, 'upstream', 'ours', n=1))
print("diff lines:", len(d))
print("\n".join(d[:160]))
