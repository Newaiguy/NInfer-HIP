import glob
for p in ['D:/ninfer-hip-migrate/build/'+n+'.txt' for n in ['_K_128','_M_32b2','_M_48','_M_96']]:
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(p.split('/')[-1],'pending'); continue
    for ln in t.splitlines():
        if ln.startswith('===') or ln.startswith('[mtp'): print(p.split('/')[-1], ln)