
import re,glob
def show(p):
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    i=t.find('===TASK'); gen=''
    if i>=0:
        j=t.find('===IDS'); gen=t[i:j if j>0 else i+300]
    m=re.search(r'--- finish=.*',t)
    print(p.split('\\')[-1].split('/')[-1].ljust(16), re.sub(r'\s+',' ',gen)[:100])
    print(' '*17,(m.group(0) if m else 'n/a'))
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_RM_*.txt')):
    show(f)
