
p=r'D:\ninfer-hip-migrate\build\_trace2_old6.txt'
b=open(p,'rb').read(64)
print(b[:32])
d=open(p,'rb').read()
print('len',len(d))
for enc in ('utf-8','utf-16'):
    try:
        s=d.decode(enc,errors='replace')
        print(enc,'count',s.count('hipLaunchKernel'))
    except Exception as e:
        print(enc,'fail',e)
