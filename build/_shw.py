import re,glob
for n in ['_W_4ke_base','_W_4ke_w0','_W_8km_base','_W_8km_w0']:
    t=open('D:/ninfer-hip-migrate/build/%s.txt'%n,'r',encoding='utf-8',errors='replace').read()
    ss=re.findall(r'\[simt-splits\][^\n]*',t); fb=re.findall(r'\[attn-fallback\][^\n]*',t)
    f=re.search(r'--- finish=([^\n]*)',t)
    i=t.find('===TASK'); ans=t[i+8:i+200].split('===IDS')[0].strip().replace('\n',' ') if i>=0 else 'NA'
    print(n.ljust(13), (ss[0] if ss else 'NO-SIMT-PRINT'), '||', (fb[0] if fb else 'no-fallback'))
    print('     ', (f.group(1) if f else ''), '| ->', ans[:110])