import io,sys
for n in ['_U_32']:
    p='D:/ninfer-hip-migrate/build/'+n+'.txt'
    t=open(p,encoding='utf-8',errors='replace').read()
    for ln in t.splitlines():
        if ln.startswith('===') or ln.startswith('[mini]') or 'error' in ln.lower(): print(n, ln)