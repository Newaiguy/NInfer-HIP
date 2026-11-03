import os, subprocess, sys
ROOT = r"D:\ninfer-hip-migrate"
OUT = os.path.join(ROOT, "build_nordc")
ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
VCVARS = r"E:\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

def vc_env():
    bat = os.path.join(OUT, "_env.bat")
    with open(bat, "w", newline="\r\n") as f:
        f.write('@echo off\ncall "%s" >nul 2>&1\nset PATH=%%PATH%%;%s\nset\n' % (VCVARS, ROCM_BIN))
    r = subprocess.run(["cmd", "/c", bat], capture_output=True)
    env = {}
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1); env[k.upper()] = v
    return env

if __name__ == "__main__":
    env = vc_env()
    p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, bufsize=0)
    out = []
    for line in iter(p.stdout.readline, b""):
        s = line.decode("utf-8", "replace")
        sys.stdout.write(s); sys.stdout.flush()
        out.append(s)
    p.wait()
    sys.stdout.write("\nrc=%d\n" % p.returncode)
