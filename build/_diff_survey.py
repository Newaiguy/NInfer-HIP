import difflib, os
up_root = r"S:\NLP自然语言\iamwavecut-ninfer-all\src"
our_root = r"D:\ninfer-hip-migrate\ninfer\src"
files = [
 r"models\qwen3_5\program\speculative\mtp.cpp",
 r"models\qwen3_5\execution\parameters.cpp",
 r"models\qwen3_5\execution\mtp.cpp",
 r"models\qwen3_5\execution\draft.cpp",
 r"models\qwen3_5\execution\ffn.cpp",
 r"models\qwen3_5\program\decode.cpp",
 r"models\qwen3_5\program\graphs.cpp",
 r"models\qwen3_5\program\prefill.cpp",
 r"models\qwen3_5\load\text.cpp",
 r"models\qwen3_5\config.cpp",
 r"ops\wrapper\linear_pair.cpp",
 r"ops\wrapper\attn_input_proj.cpp",
 r"ops\launcher\mtp_pack.cu",
]
for f in files:
    a_p = os.path.join(up_root, f); b_p = os.path.join(our_root, f)
    if not (os.path.exists(a_p) and os.path.exists(b_p)):
        print(f"{f:<55} MISSING up={os.path.exists(a_p)} ours={os.path.exists(b_p)}"); continue
    a = open(a_p, encoding='utf-8', errors='replace').read().splitlines()
    b = open(b_p, encoding='utf-8', errors='replace').read().splitlines()
    d = list(difflib.unified_diff(a, b, n=0))
    adds = sum(1 for x in d if x.startswith('+') and not x.startswith('+++'))
    dels = sum(1 for x in d if x.startswith('-') and not x.startswith('---'))
    print(f"{f:<55} up={len(a):>5} ours={len(b):>5} +{adds:<4} -{dels:<4}")
