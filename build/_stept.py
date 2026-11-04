
import re, statistics, subprocess, os, sys
model=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
os.chdir(r'D:\ninfer-hip-migrate')
for exe in [r'build\old6.exe', r'build\infer_mini_nordc.exe']:
    outp=[]
    env=dict(os.environ); env['NINFER_STEP_T']='1'
    p=subprocess.run([sys.executable, r'probe_rebuilt\run_capture.py', exe, model,
                      '--tasks','tasks_long.txt','--ctx','2048','--max-new','120','--kv','rk4v4-e8'],
                     capture_output=True, text=True, errors='replace', env=env)
    ms=[]
    for line in p.stderr.splitlines():
        m=re.search(r'\[step-t\].*?ms=([0-9.]+)', line)
        if m: ms.append(float(m.group(1)))
    if ms:
        # drop first 3 (warmup)
        body=ms[3:]
        print(exe, 'steps', len(ms), 'median %.3f'%statistics.median(body),
              'mean %.3f'%(sum(body)/len(body)), 'min %.3f max %.3f'%(min(body),max(body)))
    else:
        print(exe, 'NO step-t lines; stderr sample:', p.stderr[-300:])
    for line in p.stdout.splitlines():
        if '===END' in line: print('   ', line.strip())
