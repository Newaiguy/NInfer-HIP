for n in ['_PF_mtp','_PF_ar']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'pending'); continue
    for ln in t.splitlines():
        if 'prof' in ln or ln.startswith('===END'): print(n, ln[:150])