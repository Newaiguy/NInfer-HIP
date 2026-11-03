for n in ['_V1_ar','_V1_d2','_V1_32']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'pending'); continue
    for ln in t.splitlines():
        if ln.startswith('===END') or ln.startswith('===IDS'): print(n, ln[:120])