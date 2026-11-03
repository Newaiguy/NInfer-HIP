import re,glob
for f in sorted(glob.glob(r'D:/ninfer-hip-migrate/build/_sp*.txt')):
    t=open(f,encoding='utf-8',errors='replace').read()
    m=re.search(r'===IDS c9k===(.*?)===END',t,re.S)
    ids=m.group(1).split() if m else ['?']
    fin=re.search(r'finish=.*',t)
    print(f.split('/')[-1], ' '.join(ids[:8]), '|', fin.group(0)[:70] if fin else '')
