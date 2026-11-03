import re,sys
def parse(p):
    txt=open(p,encoding='utf-8',errors='replace').read()
    blocks=re.split(r'\[prefill-chunk\] cursor=(\d+) processed=(\d+) chunk_wall=([\d.]+) ms',txt)
    out=[]
    for i in range(1,len(blocks),4):
        cur=int(blocks[i]); proc=int(blocks[i+1]); wall=float(blocks[i+2])
        seg=blocks[i+3]
        def g(name):
            m=re.search(name+r'[^\n]*?([\d.]+)\s*ms',seg)
            return float(m.group(1)) if m else -1
        out.append((cur,proc,wall,g('mixer-attn'),g('mixer-gdn'),g('mlp')))
    return out
for p in sys.argv[1:]:
    d=parse(p)
    print('==',p,'chunks',len(d))
    for r in d[1:6]+d[-2:]:
        print('  cur=%6d proc=%4d wall=%8.1f attn=%8.1f gdn=%8.1f mlp=%8.1f'%r)
    if len(d)>4:
        st=d[1:len(d)-1]
        n=len(st)
        print('  steady avg: wall=%.1f attn=%.1f gdn=%.1f mlp=%.1f'%(
            sum(x[2] for x in st)/n,sum(x[3] for x in st)/n,sum(x[4] for x in st)/n,sum(x[5] for x in st)/n))
