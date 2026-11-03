for n in ['_CT8_48','_CT8_96']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'pending'); continue
    for ln in t.splitlines():
        if ln.startswith('===') or ln.startswith('[simt-splits'): print(n, ln)