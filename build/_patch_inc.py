import io,re
p=r"D:\ninfer-hip-migrate\ninfer\src\models\qwen3_5\execution\vision.cpp"
s=io.open(p,encoding="utf-8").read()
if "#include <set>" not in s:
    m=re.search(r"#include <[^>]+>\n", s)
    s=s[:m.end()]+"#include <set>\n"+s[m.end():]
    io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("ok")
