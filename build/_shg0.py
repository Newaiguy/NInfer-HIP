for n in ['_G0_48','_G0_32','_SP8_48']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    try: t=open(p,encoding='utf-8',errors='replace').read()
    except: print(n,'missing'); continue
    for ln in t.splitlines():
        if ln.startswith('===') or ln.startswith('[simt-splits]'): print(n, ln)