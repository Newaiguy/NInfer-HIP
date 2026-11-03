p=r'D:\ninfer-hip-migrate\build\_dfpb9.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if l.startswith('[w') or l.startswith('[trunk]')]
print(chr(10).join(ls[:9]))