p=r'D:\ninfer-hip-migrate\build\_ksdbg.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if l.startswith('[ksdbg]') or l.startswith('[trunk] vpost') or l.startswith('[wkvc]')]
print(chr(10).join(ls[:12]))
lg=open(r'D:\ninfer-hip-migrate\build\_ksdbg_log.txt',encoding='utf-8',errors='replace').read()
print([l for l in lg.splitlines() if l.startswith('rc=') or 'DONE_KSDBG' in l or 'error' in l][:6])