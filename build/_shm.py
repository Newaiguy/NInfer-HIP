import re
for n in ['_M_4ke','_M_8km','_M_16km','_M_8km_i4','_M_zh']:
    t=open('D:/ninfer-hip-migrate/build/%s.txt'%n,'r',encoding='utf-8',errors='replace').read()
    ss=re.findall(r'\[simt-splits\][^\n]*',t)
    f=re.search(r'--- finish=([^\n]*)',t)
    i=t.find('==='); ans=t[i:i+260].replace('\n',' ') if i>=0 else 'NA'
    print(n.ljust(10), (ss[0] if ss else 'NO-SIMT'))
    print('   ', (f.group(1) if f else '(no finish line)')[:110])
    print('   ->', ans[:200])