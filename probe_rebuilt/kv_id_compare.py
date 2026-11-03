
import os, re, subprocess, sys
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")

# Build a ~3k-token task file out of an existing document.
src = os.path.join(ROOT, "build", "HANDOFF_20261027.md")
text = open(src, encoding="utf-8", errors="replace").read()
extra = open(os.path.join(ROOT, "HANDOFF_20260930.md"), encoding="utf-8", errors="replace").read()
body = (text + "\n\n" + extra)[:24000]
tasks = os.path.join(ROOT, "tasks_short.txt")
open(tasks, "w", encoding="utf-8").write("###ID short\n" + body + "\n###END\n")

def run(kv, ctx=8192, gen=32):
    log = os.path.join(ROOT, "build", "_kvqual_%s.log" % kv)
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", tasks, "--ctx", str(ctx),
           "--max-new", str(gen), "--kv", kv, "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    open(log, "w", encoding="utf-8").write(r.stdout or "")
    ids = re.search(r"===IDS short=== (.*)", r.stdout or "")
    dec = re.search(r"decode=([0-9.]+)", r.stdout or "")
    pre = re.search(r"prompt=(\d+)", r.stdout or "")
    return (ids.group(1).strip().split() if ids else []), (dec.group(1) if dec else "?"), (pre.group(1) if pre else "?")

a, da, pa = run("int8")
b, db, pb = run("bf16")
print("prompt_tokens:", pa, pb)
print("decode int8=%s bf16=%s" % (da, db))
print("ids int8:", " ".join(a))
print("ids bf16:", " ".join(b))
n = min(len(a), len(b))
same = sum(1 for i in range(n) if a[i] == b[i])
print("IDENTICAL %d/%d prefix tokens" % (same, n))
for i in range(n):
    if a[i] != b[i]:
        print("first divergence at index", i, a[i], "vs", b[i]); break
