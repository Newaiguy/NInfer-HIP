p=r'D:\ninfer-hip-migrate\build\_kd2.txt'
t=open(p,encoding='utf-8',errors='replace').read()
mx=[l for l in t.splitlines() if l.startswith('[ksmax]')]
print('ksmax',len(mx)); print(chr(10).join(mx[:6]))
kg=[l for l in t.splitlines() if l.startswith('[ksg]')][:4]
print(chr(10).join(kg))