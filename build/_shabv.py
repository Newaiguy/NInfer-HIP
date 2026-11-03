import glob
for p in sorted(glob.glob('D:/ninfer-hip-migrate/build/_ABV_*.txt')):
    t=open(p,encoding='utf-8',errors='replace').read()
    end=[l for l in t.splitlines() if l.startswith('===END')]
    print(p.split('_ABV_')[-1][:-4], end[0][:110] if end else 'pending')