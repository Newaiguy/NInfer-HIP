
import re
for f in ['_za_simtoff.txt','_za_vsimtoff.txt']:
    d=open('D:/ninfer-hip-migrate/build/'+f,encoding='utf-8',errors='replace').read()
    acc=''.join(m.group(1) for m in re.finditer(r'accepted=(\d+)',d))
    fin=re.search(r'prefill=([0-9.]+) decode=([0-9.]+)',d)
    ids=re.search(r'===IDS[^\n]*',d)
    print(f,'rounds=',len(acc),'acc=',sum(int(c) for c in acc),'pat=',acc)
    print('  ',fin.group(0) if fin else None)
    print('  ',(ids.group(0)[:120] if ids else None))
    shown=0
    for line in d.splitlines():
        if '[mtp-tdbg]' in line and shown<6:
            print('   ',line.strip()); shown+=1
    print('  routes:', [l.strip() for l in d.splitlines() if 'attn-route' in l][:4])
