b=open('D:/ninfer-hip-migrate/build/_M_zh.txt','rb').read()
for enc in ('gbk','utf-8'):
    try:
        t=b.decode(enc); i=t.find('===TASK'); print(enc, '->', t[i:i+240].replace(chr(10),' ')); break
    except Exception as e: print(enc,'fail',e)