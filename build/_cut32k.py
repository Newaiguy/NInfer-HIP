import re
src = r"D:\ninfer-hip-migrate\tasks_ascii32k.txt"
d = open(src, encoding="utf-8").read()
# strip the ###ID header, keep body
lines = d.splitlines()
body = [l for l in lines if not l.startswith("###ID")]
txt = "\n".join(body)
# 82016 chars -> 45102 tokens  => ~0.55 tok/char
for name, ntok in (("a16k", 16000), ("a24k", 24000), ("a32k", 32000)):
    nchars = int(ntok / 45102 * len(txt))
    cut = txt[:nchars]
    # trim to last newline to avoid cutting mid-line
    cut = cut[: cut.rfind("\n")]
    # drop any '#' leading lines (they would break task parsing)
    cut_lines = [l for l in cut.splitlines() if not l.startswith("#")]
    out = "###ID " + name + "\n\n" + "\n".join(cut_lines)
    p = r"D:\ninfer-hip-migrate\tasks_" + name + ".txt"
    open(p, "w", encoding="utf-8", newline="\n").write(out)
    print(name, "chars", len(out), "lines", len(cut_lines))
