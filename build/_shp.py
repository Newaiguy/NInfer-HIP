import re
def show(n,label):
    t=open('D:/ninfer-hip-migrate/build/%s.txt'%n,'r',encoding='utf-8',errors='replace').read()
    ss=re.findall(r'\[simt-splits\][^\n]*',t); fb=re.findall(r'\[attn-fallback\][^\n]*',t)
    f=re.search(r'--- finish=([^\n]*)',t)
    i=t.find('===TASK'); ans=t[i:i+130].replace(chr(10),' ') if i>=0 else t[:130].replace(chr(10),' ')
    print(label,'|',(ss[0] if ss else 'no-simt'),'|',(fb[0] if fb else 'no-fb'))
    print('   ',(f.group(1) if f else '')[:100])
    print('   ->',ans[:130])
show('_P_16km_pd','A prompt-decode')
show('_P_16km_wm','B wmma-old')
t=open('D:/ninfer-hip-migrate/build/_P_16km_llama.txt','r',encoding='utf-8',errors='replace').read()
i=t.find('generate:'); print('LLAMA ->', t[i:i+200].replace(chr(10),' ')[:200] if i>=0 else t[-300:].replace(chr(10),' '))