import sys
def lines(p, tag='[dbg]'):
    return [l.rstrip('\n') for l in open(p,'r',encoding='utf-8',errors='replace') if tag in l]
a=lines(sys.argv[1]); b=lines(sys.argv[2])
print("lines",len(a),len(b))
if any(x!=y for x,y in zip(a,b)):
    n=0
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            n+=1
            if n<=6: print("DIFF@%d\n  A %s\n  B %s"%(i,x,y))
    tot=sum(1 for x,y in zip(a,b) if x!=y)
    print("TOTAL DIFF LINES",tot,"of",min(len(a),len(b)))
else:
    print("ALL IDENTICAL")
