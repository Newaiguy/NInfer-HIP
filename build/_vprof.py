import os, subprocess, re, sys
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
ART  = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
runs = [
  ("vprof_graph",  ["--kv","rk8v4","--spec","mtp","--draft-tokens","3","--max-new","32"]),
  ("vprof_nograph",["--kv","rk8v4","--spec","mtp","--draft-tokens","3","--max-new","32","--no-graph"]),
  ("vprof_ar",     ["--kv","rk8v4","--max-new","32"]),
]
for name, extra in runs:
    env = dict(os.environ); env["PYTHONIOENCODING"]="utf-8"; env["NINFER_PROFILE_VERIFY"]="1"
    env.pop("NINFER_ATTN_SIMT", None)
    log = os.path.join(ROOT,"build","_%s.txt" % name)
    cmd = [sys.executable, os.path.join(ROOT,"probe_rebuilt","run_capture.py"), EXE, ART,
           "--tasks","tasks_short.txt","--ctx","32768"] + extra
    with open(log,"wb") as f:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    txt = open(log,"r",encoding="utf-8",errors="replace").read()
    keep = [l for l in txt.splitlines() if re.search(r"verify-timing|mtp-diag|profile|decode=|IDS|rc=", l)]
    lines = []
    for l in keep[-24:]:
        lines.append("%-14s %s" % (name, l))
    with open(os.path.join(ROOT,"build","_vprof_summary.txt"),"a",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print("\n".join(lines))
