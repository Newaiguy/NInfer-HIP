p=r'D:\ninfer-hip-migrate\build\_kd2.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
ls=[l for l in t.splitlines() if l.startswith('[ksg]')]
print('ksg',len(ls))
print(chr(10).join(ls[:8]))