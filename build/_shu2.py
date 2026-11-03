for n in ['_U_48','_U_96']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'missing'); continue
    for ln in t.splitlines():
        if ln.startswith('==='): print(n, ln)