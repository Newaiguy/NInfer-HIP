import os, subprocess, sys
ROOT = r"D:\ninfer-hip-migrate"
OUT = os.path.join(ROOT, "build_nordc")
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
def vc_env():
    bat = os.path.join(OUT, "_env.bat")
    with open(bat, "w", newline="\r\n") as f:
        f.write(f'@echo off\ncall "{VCVARS}" >nul 2>&1\nset PATH=%PATH%;{ROCM_BIN}\nset\n')
    r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, errors="replace")
    env = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1); env[k.upper()] = v
    return env
if __name__ == "__main__":
    env = vc_env()
    cmd = sys.argv[1:]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    sys.stdout.write(r.stdout or "")
    if r.returncode != 0:
        sys.stderr.write((r.stderr or "")[-1500:])
        sys.stderr.write("\nrc=%d\n" % r.returncode)
