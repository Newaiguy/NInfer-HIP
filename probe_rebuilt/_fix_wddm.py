import io

c = open("bench_wddm_overhead.cu", "rb").read()
out = io.StringIO()
out.write("first bytes: %r\n" % c[:4])
i = c.find(b"#include <vector>")
out.write("around vector: %r\n" % c[i : i + 48])
# fix: decode as utf-8 with errors=replace, ensure chrono include, write back as utf-8
t = c.decode("utf-8", errors="replace")
if "#include <chrono>" not in t:
    t = t.replace("#include <vector>", "#include <vector>\n#include <chrono>")
t = t.replace("`n", "\n")  # fix any literal backtick-n from earlier PS edit
open("bench_wddm_overhead.cu", "w", encoding="utf-8", newline="\n").write(t)
out.write("fixed, chrono present: %s\n" % ("#include <chrono>" in t))
open("_diag.txt", "w").write(out.getvalue())
