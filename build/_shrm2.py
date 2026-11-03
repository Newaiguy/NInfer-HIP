
import re,glob
def show(p):
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    i=t.find('===TASK'); gen=''
    if i>=0:
        j=t.find('===IDS'); gen=t[i:j if j>0 else i+400]
    else:
        gen=t[:200]
    ms=re.findall(r'--- finish=[^\n]*',t)
    acc=re.findall(r'accepted=\d+',t)
    print(p.split('/')[-1].ljust(18), re.sub(r'\s+',' ',gen)[:90])
    print(' '*19,(ms[-1] if ms else 'n/a'), (acc[-1] if acc else ''))
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_RM_*.txt')):
    if 'cp16' in f or 'cp8' in f or 'cp4' in f or 'cp23' in f: continue
    show(f)
