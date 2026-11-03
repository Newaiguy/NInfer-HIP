
import difflib
a = open(r"S:\NLP自然语言\iamwavecut-ninfer-all\src\models\qwen3_5\execution\text.cpp", encoding="utf-8", errors="replace").read().splitlines()
b = open(r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\text.cpp", encoding="utf-8", errors="replace").read().splitlines()
print("upstream lines", len(a), "local lines", len(b))
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
ops = [op for op in sm.get_opcodes() if op[0] != 'equal']
print("diff blocks:", len(ops))
for tag,i1,i2,j1,j2 in ops:
    print("=== %s up[%d:%d] local[%d:%d]" % (tag,i1+1,i2,j1+1,j2))
    for line in a[i1:i2][:8]: print("   - " + line[:170])
    for line in b[j1:j2][:8]: print("   + " + line[:170])
