p=r'D:\ninfer-hip-migrate\build\_bat_out.txt'
b=open(p,'rb').read()
for enc in ('utf-8','gbk','utf-16'):
    try:
        s=b.decode(enc); print('ENC',enc,'OK len',len(s)); print(s[:1800]); break
    except Exception as e: print('ENC',enc,'fail')