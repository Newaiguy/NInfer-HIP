# -*- coding: utf-8 -*-
import os, re, subprocess
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")
mk = os.path.join(ROOT, "tasks_c9k.txt")

def run(tag, kv, env_extra):
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"; env.update(env_extra)
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", mk, "--ctx", "16384",
           "--max-new", "16", "--kv", kv, "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    ids = re.search(r"===IDS c9k=== (.*)", out)
    txt = re.search(r"===TASK c9k===\n(.*?)===IDS", out, re.S)
    dec = re.search(r"decode=([0-9.]+)", out)
    fb = "FALLBACK" if "wmma-fallback" in out else ""
    print("%-12s decode=%-8s %s" % (tag, dec.group(1) if dec else "?", fb))
    print("   txt %r" % (txt.group(1).strip()[:100] if txt else "(none)"))
    print("   ids %s" % (ids.group(1).strip()[:110] if ids else ""))

run("int8_simt", "int8", {})
run("int8_wmma", "int8", {"NINFER_ATTN_SIMT": "0"})
