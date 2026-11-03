
import re,glob
def show(p):
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    body=t
    i=body.find('===TASK')
    gen=''
    if i>=0:
        j=body.find('===IDS')
        gen=body[i:j if j>0 else i+300]
    m=re.search(r'--- finish=.*',body)
    print(p.split('/')[-1].ljust(18), re.sub(r'\s+',' ',gen)[:110])
    print(' '*19,(m.group(0) if m else 'n/a'))
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_ST_*.txt')):
    show(f)
