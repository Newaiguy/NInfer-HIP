p=r'D:\ninfer-hip-migrate\build\_ksdbg.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if l.startswith('[ksdbg]') or l.startswith('[kssum]') or l.startswith('[trunk] vpost')]
print(chr(10).join(ls[:10]))