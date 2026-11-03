# -*- coding: utf-8 -*-
import os, re, subprocess
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")
tasks = os.path.join(ROOT, "tasks_short.txt")

def run(tag, env_extra):
    log = os.path.join(ROOT, "build", "_kvint8_%s.log" % tag)
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"; env.update(env_extra)
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", tasks, "--ctx", "8192",
           "--max-new", "48", "--kv", "int8", "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    open(log, "w", encoding="utf-8").write(out)
    ids = re.search(r"===IDS short=== (.*)", out)
    dec = re.search(r"decode=([0-9.]+)", out)
    pre = re.search(r"prompt=(\d+)", out)
    return (ids.group(1).strip().split() if ids else []), (dec.group(1) if dec else "?"), (pre.group(1) if pre else "?")

a, da, pa = run("wmma_ref", {"NINFER_ATTN_SIMT": "0"})
b, db, pb = run("simt_new", {})
print("prompt_tokens:", pa, pb)
print("decode  wmma=%s   simt=%s" % (da, db))
print("ids wmma:", " ".join(a))
print("ids simt:", " ".join(b))
n = min(len(a), len(b))
same = sum(1 for i in range(n) if a[i] == b[i])
print("IDENTICAL %d/%d" % (same, n))
for i in range(n):
    if a[i] != b[i]:
        print("first divergence at index", i, a[i], "vs", b[i]); break
