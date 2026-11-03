import io
p=r'D:\ninfer-hip-migrate\build\_chattest.txt'
s=open(p,'rb').read().decode('utf-8','replace')
print(s[:4000])
print('LEN',len(s))