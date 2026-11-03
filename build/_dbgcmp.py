
import re,sys
def parse(p):
    out=[]
    for line in open(p,'r',encoding='utf-8',errors='replace'):
        if '[dbg]' not in line: continue
        m=re.match(r'\[dbg\] (\S+) layer=(-?\d+) T=(\d+) sum=(\S+) \|v\|=(\S+) min=(\S+) max=(\S+) nan/inf=(\d+) zero=([\d.]+)%',line)
        if not m: 
            out.append(('RAW',line.strip())); continue
        out.append((m.group(1),int(m.group(2)),int(m.group(3)),float(m.group(4)),float(m.group(5)),float(m.group(6)),float(m.group(7)),int(m.group(8))))
    return out
a=parse(sys.argv[1]); b=parse(sys.argv[2])
print("recs",len(a),len(b))
n=min(len(a),len(b))
for i in range(n):
    x,y=a[i],b[i]
    if x[0]=='RAW' or y[0]=='RAW': continue
    if x[0]!=y[0] or x[1]!=y[1]:
        print("ALIGN MISMATCH at",i,x[:2],y[:2]); break
    rel=0.0
    if abs(y[4])>0 or abs(x[4])>0:
        rel=abs(y[4]-x[4])/max(abs(x[4]),1e-9)
    flag='  <<<' if rel>0.02 else ''
    if i<200 or rel>0.02:
        print(f"{i:4d} {x[0]:>12s} L{x[1]:02d} sum={x[3]:.6g} vs {y[3]:.6g} rel={rel:.3e} max={x[6]:.4g}/{y[6]:.4g}{flag}")
    if i>=200 and rel>0.02:
        pass
