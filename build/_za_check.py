
import re
for f in ['_za_base.txt','_za_zero.txt']:
    d=open('D:/ninfer-hip-migrate/build/'+f,encoding='utf-8',errors='replace').read()
    acc=''.join(m.group(1) for m in re.finditer(r'accepted=(\d+)',d))
    ids=re.search(r'===IDS[^\n]*',d)
    fin=re.search(r'prefill=([0-9.]+) decode=([0-9.]+)',d)
    print(f, 'rounds=',len(acc),'acc=',sum(int(c) for c in acc),'pat=',acc)
    print('  ',fin.group(0) if fin else None)
    print('  ',ids.group(0) if ids else None)
    print('  tdbg:', d.count('[mtp-tdbg]'))
    for line in d.splitlines():
        if '[mtp-tdbg]' in line:
            print('   ',line.strip())
