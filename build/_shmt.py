import glob
for p in sorted(glob.glob('D:/ninfer-hip-migrate/build/_S_*.txt')+glob.glob('D:/ninfer-hip-migrate/build/_W8_*.txt')+glob.glob('D:/ninfer-hip-migrate/build/_W12_*.txt')+glob.glob('D:/ninfer-hip-migrate/build/_M_96.txt')):
    t=open(p,encoding='utf-8',errors='replace').read()
    for ln in t.splitlines():
        if ln.startswith('===END') or ln.startswith('===IDS'): print(p.split('/')[-1], ln)