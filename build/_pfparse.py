import re, sys
T = re.compile(r'total ([\d.]+) ms')
O = re.compile(r'^\s*([A-Za-z][\w-]*)\s+([\d.]+) ms\s+x(\d+)\s*$')
def parse(p):
    blocks=[]; cur=None
    for line in open(p,'r',encoding='utf-16',errors='replace'):
        m=T.search(line)
        if m: cur={'total':float(m.group(1)),'ops':{}}; blocks.append(cur); continue
        m=O.match(line.rstrip('\r\n'))
        if m and cur is not None: cur['ops'][m.group(1)]=float(m.group(2))
    return blocks
A=parse(sys.argv[1]); B=parse(sys.argv[2])
print('blk   total_old6  total_cur   d%  | attn_old attn_cur | gdn_old gdn_cur | mlp_old mlp_cur')
for i in range(min(len(A),len(B))):
    a,b=A[i],B[i]
    if a['total']<200 and b['total']<200: continue
    f=lambda d,k: d['ops'].get(k,0.0)
    print('%2d %10.1f %10.1f %+5.1f%% | %8.1f %8.1f | %7.1f %7.1f | %7.1f %7.1f' % (
        i,a['total'],b['total'],100.0*(b['total']-a['total'])/a['total'],
        f(a,'mixer-attn'),f(b,'mixer-attn'),f(a,'mixer-gdn'),f(b,'mixer-gdn'),f(a,'mlp'),f(b,'mlp')))
sa=sum(x['total'] for x in A); sb=sum(x['total'] for x in B)
print('SUM %.1f / %.1f  (%+.1f%%)' % (sa,sb,100.0*(sb-sa)/sa))
