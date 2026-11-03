for n in ['_G0_32b','_G0_96','_G6_32b']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'missing'); continue
    for ln in t.splitlines():
        if ln.startswith('==='): print(n, ln)