p=r'D:\ninfer-hip-migrate\build\_kd1.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
for l in t.splitlines():
    if l.startswith('[kssum]') or l.startswith('[ksact]') or l.startswith('[ksg]'):
        print(l[:150])
        break
ls=[l for l in t.splitlines() if l.startswith('[kssum]')]
print(len(ls))
print(chr(10).join(ls[:6]))