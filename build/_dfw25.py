p=r'D:\ninfer-hip-migrate\build\_kd2.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
ls=[l for l in t.splitlines() if l.startswith('[ksw15]')]
print('ksw15',len(ls))
print(chr(10).join(ls[:6]))
kg=[l for l in t.splitlines() if l.startswith('[ksg]')][:4]
print(chr(10).join(kg))