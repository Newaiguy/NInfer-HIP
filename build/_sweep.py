import os, subprocess, re, sys
ROOT = r"D:\ninfer-hip-migrate"
EXE  = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
ART  = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
tasks = [("tasks_t500.txt",529),("tasks_t3k.txt",2809),("tasks_c9k.txt",4781),("tasks_short.txt",5642)]
out_path = os.path.join(ROOT,"build","_sweep.txt")
lines = []
for tf, n in tasks:
    for label, simt in [("SIMT","1"),("WMMA","0")]:
        env = dict(os.environ)
        env["PYTHONIOENCODING"]="utf-8"
        env["NINFER_ATTN_SIMT"]=simt
        cmd = [sys.executable, os.path.join(ROOT,"probe_rebuilt","run_capture.py"), EXE, ART,
               "--tasks", tf, "--ctx", "32768", "--max-new", "4", "--kv", "bf16", "--no-graph"]
        try:
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, timeout=1800)
            txt = (p.stdout or b"").decode("utf-8","replace") + (p.stderr or b"").decode("utf-8","replace")
        except subprocess.TimeoutExpired:
            txt = "TIMEOUT"
        m = re.search(r"===IDS[^=]*===\s*([0-9 ]+)", txt)
        ids = m.group(1).strip() if m else "NONE"
        dec = re.search(r"decode=([0-9.]+)", txt)
        lines.append("%-16s n=%-5d %s ids=%s dec=%s rc=%s" % (tf, n, label, ids, dec.group(1) if dec else "?", p.returncode))
        with open(out_path,"w",encoding="utf-8") as f:
            f.write("\n".join(lines)+"\n")
print("\n".join(lines))
