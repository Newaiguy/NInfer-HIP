
import re,io,sys
def show(p):
    try:
        t=open(p,'r',encoding='utf-8',errors='replace').read()
    except Exception as e:
        print(p,'ERR',e); return
    i=t.find('---')
    body=t[:t.find('prefill=')-0] if 'prefill=' in t else t
    # print generation section: text before first [mini or finish
    lines=[l for l in t.splitlines() if not re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|attn-env)',l)]
    txt='\n'.join(lines)
    j=txt.find('--- finish')
    if '--- finish' in txt: txt=txt[:txt.find('--- finish')]
    m=re.search(r'--- finish=.*',t)
    print('=====',p)
    print(txt.strip()[:400])
    print('SPD:',m.group(0) if m else 'n/a')
for f in ['_Q_16ke.txt','_Q_23ke.txt','_Q_8ke.txt']:
    show('D:/ninfer-hip-migrate/build/'+f)
