import os
tags=['1km','1ke','4km','4ke','8km','8ke','16km','16ke','23km','23ke']
for t in tags:
    src='D:/ninfer-hip-migrate/tasks_cp'+t+'.txt'
    if not os.path.exists(src): print('miss',src); continue
    txt=open(src,'r',encoding='utf-8').read()
    i=txt.find(chr(10))
    body=txt[i+1:]
    open('D:/ninfer-hip-migrate/build/lp_'+t+'.txt','w',encoding='utf-8',newline=chr(10)).write(body)
    print('lp_'+t, len(body))