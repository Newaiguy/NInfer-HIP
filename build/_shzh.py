t=open('D:/ninfer-hip-migrate/build/_M_zh.txt','r',encoding='utf-8',errors='replace').read()
i=t.find('===TASK'); print(t[i:i+400])
j=t.find('--- finish'); print(t[j:j+120])