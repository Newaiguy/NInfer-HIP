import sys, os, subprocess, hashlib
R = 'D:/ninfer-hip-migrate'
sys.path.insert(0, R + '/probe_rebuilt')
import full_rebuild as fr
CL = None
for p in fr.ENV.get('PATH', '').split(';'):
    if p and os.path.exists(os.path.join(p, 'cl.exe')):
        CL = os.path.join(p, 'cl.exe'); break
if CL is None:
    print('NO_CL'); sys.exit(2)
INC = ['/I' + i[2:] for i in fr.COMMON_INCS] + ['/IC:\\Program Files\\AMD\\ROCm\\7.2\\include',
       '/I' + R + '/ninfer/third_party/cpp-httplib']
FLAGS = ['/std:c++20', '/O2', '/EHsc', '/Zc:__cplusplus', '/utf-8', '/D__HIP_PLATFORM_AMD__',
         '/DWIN32_LEAN_AND_MEAN', '/DNOMINMAX', '/DUTF8PROC_STATIC']
src = os.path.normpath(fr.SRC + '/../apps/serve_mini/main.cpp')
obj = os.path.join(fr.OUT, 'serve_mini_qk3.obj')
cmd = [CL] + FLAGS + INC + ['/c', src, '/Fo' + obj]
r = subprocess.run(cmd, capture_output=True, text=True, errors='replace', env=fr.ENV, timeout=3600)
out = (r.stdout or '') + (r.stderr or '')
open(R + '/build/_serve_qk3_build.log', 'w', encoding='utf8').write(out)
if r.returncode != 0:
    errs = [l for l in out.splitlines() if 'error' in l.lower()]
    print('FAIL rc=', r.returncode, 'errlines=', len(errs))
    for l in errs[:10]:
        print(l.encode('ascii', 'replace').decode('ascii')[:220])
    sys.exit(3)
print('OK compile')
EXE = R + '/build/infer_serve_qk3.exe'
r2 = subprocess.run([sys.executable, R + '/build/_link_serve_tp.py', 'serve_mini_qk3.obj', EXE],
                    capture_output=True, text=True, errors='replace', cwd=R, timeout=5400)
print('LINK rc=', r2.returncode)
for l in ((r2.stdout or '')[-500:] + (r2.stderr or '')[-500:]).splitlines():
    print(l.encode('ascii', 'replace').decode('ascii')[:220])
if r2.returncode != 0: sys.exit(4)
d = open(EXE, 'rb').read(); print('EXE', len(d), hashlib.sha256(d).hexdigest().upper())