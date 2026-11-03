def grab(f, tag):
    return [l.rstrip() for l in open(f,encoding='utf-8',errors='replace') if l.startswith('['+tag+']')]
for tag in ['simt-k','simt-smax','simt-upd','simt-dbg2']:
    a=sorted(grab(r'D:/ninfer-hip-migrate/build/_sd_a.txt',tag))
    b=sorted(grab(r'D:/ninfer-hip-migrate/build/_sd_b.txt',tag))
    same = a==b
    d=sum(1 for x,y in zip(a,b) if x!=y)
    print(tag,'n=',len(a),'SORTED_SAME' if same else f'sorted diff={d}')
    if not same:
        for x,y in zip(a,b):
            if x!=y:
                print('  A:',x[:150]); print('  B:',y[:150]); break
