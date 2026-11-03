import os, subprocess, re, sys
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
ART  = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
runs = [
  ("t500_mtp",  "tasks_t500.txt", ["--kv","rk8v4","--spec","mtp","--draft-tokens","3","--max-new","24","--no-graph"]),
  ("t500_ar",   "tasks_t500.txt", ["--kv","rk8v4","--max-new","24","--no-graph"]),
  ("t3k_mtp",   "tasks_t3k.txt",  ["--kv","rk8v4","--spec","mtp","--draft-tokens","3","--max-new","24","--no-graph"]),
]
out = os.path.join(ROOT,"build","_vprof2_summary.txt")
open(out,"w").close()
for name, tf, extra in runs:
    env = dict(os.environ); env["PYTHONIOENCODING"]="utf-8"; env["NINFER_PROFILE_VERIFY"]="1"
    log = os.path.join(ROOT,"build","_%s.txt" % name)
    cmd = [sys.executable, os.path.join(ROOT,"probe_rebuilt","run_capture.py"), EXE, ART,
           "--tasks",tf,"--ctx","32768"] + extra
    with open(log,"wb") as f:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    txt = open(log,"r",encoding="utf-8",errors="replace").read()
    keep = [l for l in txt.splitlines() if re.search(r"verify-timing|END |rc=", l)]
    block = ["%-10s %s" % (name, l) for l in keep]
    with open(out,"a",encoding="utf-8") as f: f.write("\n".join(block)+"\n")
    print("\n".join(block))
