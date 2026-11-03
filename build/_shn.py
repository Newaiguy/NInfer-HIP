import re
for n in ['_N_16km_c16','_N_16km_s64','_N_16km_s128','_N_16km_i4','_N_23km']:
    t=open('D:/ninfer-hip-migrate/build/%s.txt'%n,'r',encoding='utf-8',errors='replace').read()
    ss=re.findall(r'\[simt-splits\][^\n]*',t)
    f=re.search(r'--- finish=([^\n]*)',t)
    i=t.find('===TASK'); ans=t[i:i+120].replace(chr(10),' ') if i>=0 else 'NA'
    print(n.ljust(14), (ss[0] if ss else 'NO-SIMT'))
    print('    ', (f.group(1) if f else '')[:100])
    print('    ->', ans[:110])