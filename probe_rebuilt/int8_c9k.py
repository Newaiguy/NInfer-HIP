# -*- coding: utf-8 -*-
import os, re, subprocess
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")
body = open(os.path.join(ROOT, "tasks_long.txt"), encoding="utf-8", errors="replace").read()
raw = body.split("###END")[0]
raw = raw.split("\n", 1)[1] if raw.startswith("###ID") else raw
print("chars:", len(raw))
mk = os.path.join(ROOT, "tasks_c9k.txt")
open(mk, "w", encoding="utf-8").write("###ID c9k\n" + raw[:9000] + "\n###END\n")

def run(tag, kv, ctx=16384, gen=16):
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", mk, "--ctx", str(ctx),
           "--max-new", str(gen), "--kv", kv, "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    txt = re.search(r"===TASK c9k===\n(.*?)===IDS", out, re.S)
    dec = re.search(r"decode=([0-9.]+)", out); pre = re.search(r"prefill=([0-9.]+)", out)
    pt = re.search(r"prompt=(\d+)", out); err = re.search(r"error: (.*)", out)
    print("%-8s prompt=%-6s prefill=%-8s decode=%-8s %s" % (tag, pt.group(1) if pt else "?",
          pre.group(1) if pre else "?", dec.group(1) if dec else "?", err.group(1) if err else ""))
    print("   %r" % (txt.group(1).strip()[:120] if txt else "(no text)"))

run("int8", "int8")
run("bf16", "bf16")
