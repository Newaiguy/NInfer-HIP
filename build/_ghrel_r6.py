import json, subprocess, os
ROOT = r"D:\ninfer-hip-migrate"
GH = r"H:\tools\bin\gh.exe"
env = dict(os.environ); env["GH_CONFIG_DIR"] = "H:/tools/gh-config"
body = open(os.path.join(ROOT, r"build\_relnotes_r6.md"), encoding="utf-8").read()
payload = {"tag_name": "v0.1.0-pre-r6", "target_commitish": "main",
           "name": "NInfer-HIP 0.1.0-pre-r6 \u2014 prefill \u81ea\u52a8\u5206\u6863\uff0c8K~126K \u5168\u7ebf +10~15%",
           "body": body, "prerelease": True, "draft": False}
jp = os.path.join(ROOT, r"build\_ghrel_body.json")
open(jp, "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False))
r = subprocess.run([GH, "api", "repos/Newaiguy/NInfer-HIP/releases", "-X", "POST", "--input", jp],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
print("CREATE rc=", r.returncode)
print((r.stdout or "")[:400].replace("\n", " "))
print("ERR:", (r.stderr or "")[:400].replace("\n", " "))
if r.returncode == 0:
    exe = os.path.join(ROOT, r"releases\infer-hip-0.1.0-pre-r6\bin\ninfer_mini_nordc.exe")
    bat = os.path.join(ROOT, r"releases\infer-hip-0.1.0-pre-r6\bin\chat.bat")
    u = subprocess.run([GH, "release", "upload", "v0.1.0-pre-r6", exe, bat, "-R", "Newaiguy/NInfer-HIP"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    print("UPLOAD rc=", u.returncode)
    print((u.stdout or "")[:600].replace("\n", " "))
    print("UERR:", (u.stderr or "")[:600].replace("\n", " "))
