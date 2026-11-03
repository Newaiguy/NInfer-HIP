import glob
for p in sorted(glob.glob('D:/ninfer-hip-migrate/build/_D1_*.txt')):
    t=open(p,encoding='utf-8',errors='replace').read()
    for ln in t.splitlines():
        if ln.startswith('==='): print(p.split('/')[-1], ln)