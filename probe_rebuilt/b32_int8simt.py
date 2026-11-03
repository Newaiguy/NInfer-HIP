# -*- coding: utf-8 -*-
import os, re, subprocess
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
MODEL= r"E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer"
RUN  = r"D:\anaconda3\python.exe"
CAP  = os.path.join(ROOT, "probe_rebuilt", "run_capture.py")
tasks = os.path.join(ROOT, "tasks_long.txt")

def run(tag, kv, env_extra, gen=20):
    log = os.path.join(ROOT, "build", "_b32_%s.log" % tag)
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"; env.update(env_extra)
    cmd = [RUN, CAP, EXE, MODEL, "--tasks", tasks, "--ctx", "32768",
           "--max-new", str(gen), "--kv", kv, "--temp", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    open(log, "w", encoding="utf-8").write(out)
    ids = re.search(r"===IDS long=== (.*)", out)
    dec = re.search(r"decode=([0-9.]+)", out)
    pre = re.search(r"prefill=([0-9.]+)", out)
    txt = re.search(r"===TASK long===\n(.*?)===IDS", out, re.S)
    return dict(tag=tag,
                ids=(ids.group(1).strip().split() if ids else []),
                dec=dec.group(1) if dec else "?", pre=pre.group(1) if pre else "?",
                txt=(txt.group(1).strip()[:160] if txt else ""))

res = []
res.append(run("int8_simt", "int8", {}))
res.append(run("int8_wmma", "int8", {"NINFER_ATTN_SIMT": "0"}))
res.append(run("bf16_simt", "bf16", {}))
for r in res:
    print("%-11s prefill=%-8s decode=%-8s" % (r["tag"], r["pre"], r["dec"]))
    print("   text: %r" % r["txt"])
    print("   ids : %s" % " ".join(r["ids"][:14]))
s = res[0]["ids"]; w = res[1]["ids"]; f = res[2]["ids"]
for name, x, y in (("simt_vs_wmma", s, w), ("simt_vs_bf16", s, f)):
    n = min(len(x), len(y)); same = sum(1 for i in range(n) if x[i]==y[i])
    div = next((i for i in range(n) if x[i]!=y[i]), -1)
    print("%-14s identical %d/%d  first_div=%d" % (name, same, n, div))
