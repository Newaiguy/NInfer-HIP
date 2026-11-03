for n in ['_FU_48','_FU_32']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'missing'); continue
    for ln in t.splitlines():
        if ln.startswith('==='): print(n, ln)