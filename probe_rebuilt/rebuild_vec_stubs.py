import os, subprocess, sys, time
ROOT = r"D:\ninfer-hip-migrate"
PR = os.path.join(ROOT, "probe_rebuilt")
stubs = ["iq1_m","iq1_s","iq2_s","iq2_xs","iq2_xxs","iq3_s","iq3_xxs","iq4_nl","iq4_xs",
         "q2_k","q3_k","q4_k","q5_k","q6_k","q8_0"]
ENV = dict(os.environ)
ENV["NINFER_EXTRA_DEFS"] = "-DNINFER_VEC_DEBUG_OFF"

def run(args, label):
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True,
                       errors="replace", env=ENV)
    dt = time.time() - t0
    ok = r.returncode == 0
    tail = ""
    if not ok:
        errs = [l for l in (r.stdout + r.stderr).splitlines() if "error:" in l]
        tail = " | ".join(errs[:3])[:400] or (r.stdout + r.stderr)[-400:]
    print("%-52s rc=%d %5.1fs %s" % (label, r.returncode, dt, tail), flush=True)
    return ok
fails = []
for s in stubs:
    rel = "ops/linear/gguf/ggml_vec_%s.cu" % s
    if not run([os.path.join(PR,"compile_one.py"), rel], "compile " + s):
        fails.append("compile " + s); continue
    if not run([os.path.join(PR,"swap_lib.py"), rel], "swap    " + s):
        fails.append("swap " + s)
print("FAILS:", fails if fails else "none", flush=True)
if not fails:
    env = dict(os.environ); env["NINFER_NORDC"] = "1"
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(PR,"link_exe.py")], cwd=ROOT,
                       capture_output=True, text=True, errors="replace", env=env)
    exe = os.path.join(ROOT, "build", "ninfer_mini_nordc.exe")
    print("link rc=%d %.1fs size=%s" % (r.returncode, time.time()-t0,
          os.path.getsize(exe) if os.path.exists(exe) else "MISSING"), flush=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-1500:])
