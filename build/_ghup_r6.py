import subprocess, os
ROOT = r"D:\ninfer-hip-migrate"
BIN = os.path.join(ROOT, r"releases\infer-hip-0.1.0-pre-r6\bin")
GH = r"H:\tools\bin\gh.exe"
env = dict(os.environ); env["GH_CONFIG_DIR"] = "H:/tools/gh-config"
r = subprocess.run([GH, "release", "upload", "v0.1.0-pre-r6",
                    "ninfer_mini_nordc.exe", "chat.bat", "-R", "Newaiguy/NInfer-HIP"],
                   cwd=BIN, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
print("UPLOAD rc=", r.returncode)
print("OUT:", (r.stdout or "")[:600].replace("\n", " | "))
print("ERR:", (r.stderr or "")[:600].replace("\n", " | "))
