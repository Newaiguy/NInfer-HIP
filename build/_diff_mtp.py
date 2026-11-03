import difflib, io
up = r"S:\NLP自然语言\iamwavecut-ninfer-all\src\models\qwen3_5\execution\mtp.cpp"
ours = r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\mtp.cpp"
a = open(up, encoding='utf-8', errors='replace').read().splitlines()
b = open(ours, encoding='utf-8', errors='replace').read().splitlines()
d = list(difflib.unified_diff(a, b, 'upstream', 'ours', n=2))
print("\n".join(d[:200]))
print("...total diff lines:", len(d))
