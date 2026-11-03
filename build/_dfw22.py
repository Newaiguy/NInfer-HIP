p=r'D:\ninfer-hip-migrate\build\_kd1.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if l.startswith('[kssum]') or l.startswith('[ksact]')][:6]
print(chr(10).join(ls))