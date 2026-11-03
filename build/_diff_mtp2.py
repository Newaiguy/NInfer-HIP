import difflib
pairs = [
 (r"S:\NLP自然语言\iamwavecut-ninfer-all\src\ops\wrapper\linear_pair.cpp",
  r"D:\ninfer-hip-migrate\ninfer\src\ops\wrapper\linear_pair.cpp"),
 (r"S:\NLP自然语言\iamwavecut-ninfer-all\src\models\qwen3_5\execution\parameters.cpp",
  r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\parameters.cpp"),
]
for up, ours in pairs:
    a = open(up, encoding='utf-8', errors='replace').read().splitlines()
    b = open(ours, encoding='utf-8', errors='replace').read().splitlines()
    d = list(difflib.unified_diff(a, b, 'upstream', 'ours', n=1))
    print("="*90)
    print(up.split('\\')[-1], "diff lines:", len(d))
    print("\n".join(d[:120]))
