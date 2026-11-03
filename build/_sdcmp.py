import re
def grab(f, tag):
    out=[]
    for line in open(f,encoding='utf-8',errors='replace'):
        if line.startswith('['+tag+']'): out.append(line.strip())
    return out
for tag in ['simt-loop','simt-peek','simt-k','simt-smax','simt-upd','simt-dbg2']:
    a=grab(r'D:/ninfer-hip-migrate/build/_sd_a.txt',tag)
    b=grab(r'D:/ninfer-hip-migrate/build/_sd_b.txt',tag)
    d=0; first=None
    for i in range(min(len(a),len(b))):
        if a[i]!=b[i]:
            d+=1
            if first is None: first=(i,a[i],b[i])
    print(tag, 'n=',len(a),len(b),'diff=',d)
    if first: print('  A:',first[1][:160]); print('  B:',first[2][:160])
