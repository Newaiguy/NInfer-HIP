import os, sys, time, ctypes, ctypes.wintypes as wt, subprocess
sys.path.insert(0, r'D:\ninfer-hip-migrate\probe_rebuilt')
import run_capture as rc
k32 = ctypes.windll.kernel32
def cpu_times(h):
    c=wt.FILETIME(); e=wt.FILETIME(); k=wt.FILETIME(); u=wt.FILETIME()
    if not k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)): return None
    cv=lambda ft: (ft.dwHighDateTime<<32)|ft.dwLowDateTime
    return (cv(k)+cv(u))/1e7
env=rc.vc_env(); env.setdefault('SystemRoot', os.environ.get('SystemRoot', r'C:\WINDOWS'))
root=r'D:\ninfer-hip-migrate'; model=r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer'
log=open(os.path.join(root,'build','_stepcpu.log'),'w')
for exe in ['build/infer_mini_nordc.exe','build/old6.exe']:
    base=None
    for mn in ['1','12']:
        args=[exe, model, '--tasks','tasks_cp1km.txt','--ctx','2048','--max-new',mn,'--kv','rk4v4-e8']
        t0=time.time(); p=subprocess.Popen(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        t=0.0
        while p.poll() is None:
            c=cpu_times(int(p._handle))
            if c: t=c
            time.sleep(0.001)
        p.wait(); wall=time.time()-t0
        out=p.stdout.read().decode('utf-8','replace')
        line=[l for l in out.splitlines() if '===END' in l]
        if mn=='1': base=t
        log.write('%s mn=%s cpu=%.3f d_cpu=%s wall=%.2f :: %s\n'%(exe,mn,t,('%.3f'%(t-base)) if base else '-',wall,line[0] if line else 'NONE')); log.flush()
log.write('ALLDONE\n'); log.close()