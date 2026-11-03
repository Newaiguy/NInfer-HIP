# -*- coding: utf-8 -*-
import os, re, subprocess
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")

# build ~12K-token and ~20K-token prompt files from existing docs
src = os.path.join(ROOT, "tasks_long.txt")
body = open(src, encoding="utf-8", errors="replace").read()
# strip the ###ID/###END wrapper, keep raw text
raw = body.split("###END")[0]
raw = raw.split("\n", 1)[1] if raw.startswith("###ID") else raw
for name, nchar in (("tasks_12k.txt", 34000), ("tasks_20k.txt", 56000)):
    p = os.path.join(ROOT, name)
    open(p, "w", encoding="utf-8").write("###ID " + name.split("_")[1].split(".")[0] + "\n" + raw[:nchar] + "\n###END\n")

def run(tag, tasks, kv, ctx, gen=16):
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", tasks, "--ctx", str(ctx),
           "--max-new", str(gen), "--kv", kv, "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    mid = re.search(r"===ID (\w+)===", out)
    name = mid.group(1) if mid else "?"
    txt = re.search(r"===TASK " + name + r"===\n(.*?)===IDS", out, re.S)
    dec = re.search(r"decode=([0-9.]+)", out)
    pre = re.search(r"prefill=([0-9.]+)", out)
    ptok = re.search(r"prompt=(\d+)", out)
    return dict(tag=tag, dec=dec.group(1) if dec else "?", pre=pre.group(1) if pre else "?",
                ptok=ptok.group(1) if ptok else "?",
                txt=(txt.group(1).strip()[:110] if txt else "(no text)"))

for tag, tasks, ctx in (("12k_int8", "tasks_12k.txt", 16384),
                        ("12k_bf16", "tasks_12k.txt", 16384)):
    r = run(tag, tasks, "int8" if "int8" in tag else "bf16", ctx)
    print("%-10s prompt=%-6s prefill=%-8s decode=%-8s" % (r["tag"], r["ptok"], r["pre"], r["dec"]))
    print("   %r" % r["txt"])
