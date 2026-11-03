p=r'D:\ninfer-hip-migrate\build\_XR0.txt'
t=open(p,'r',encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if 'xchk' in l]
print('xchk lines', len(ls))
print(chr(10).join(ls[:60]))
print('---tail---')
print(chr(10).join(t.splitlines()[-12:]))