def grab(f, tag):
    return [l.rstrip() for l in open(f,encoding='utf-8',errors='replace') if l.startswith('['+tag+']')]
a=grab(r'D:/ninfer-hip-migrate/build/_sd_a.txt','simt-qraw')
b=grab(r'D:/ninfer-hip-migrate/build/_sd_b.txt','simt-qraw')
print('counts',len(a),len(b))
print('A first 3:'); [print('  ',x) for x in a[:3]]
print('B first 3:'); [print('  ',x) for x in b[:3]]
sa,sb=sorted(a),sorted(b)
print('sorted same:', sa==sb)
n=0
for x,y in zip(a,b):
    if x!=y:
        n+=1
        if n<=5: print('DIFF A:',x); print('     B:',y)
print('positional diffs',n)
