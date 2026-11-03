p=r'D:\ninfer-hip-migrate\build\_ksdbg.txt'
t=open(p,encoding='utf-8',errors='replace').read()
print('len',len(t))
print(t[:600])
print('----')
print(t[-600:])