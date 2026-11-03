
import re
t=open('build/_i4_32k_prof.txt','rb').read().decode('utf-8','replace').splitlines()
rows=[]
cur=None
for i,l in enumerate(t):
    m=re.search(r'\[prefill-chunk\] cursor=(\d+) processed=(\d+) chunk_wall=([\d.]+)', l)
    if m:
        cur=dict(cursor=int(m.group(1)), proc=int(m.group(2)), wall=float(m.group(3)), attn=0.0, gdn=0.0, mlp=0.0)
        rows.append(cur)
    m2=re.match(r'\s+mixer-attn\s+([\d.]+) ms', l)
    if m2 and cur is not None: cur['attn']=float(m2.group(1))
    m3=re.match(r'\s+mixer-gdn\s+([\d.]+) ms', l)
    if m3 and cur is not None: cur['gdn']=float(m3.group(1))
    m4=re.match(r'\s+mlp\s+([\d.]+) ms', l)
    if m4 and cur is not None: cur['mlp']=float(m4.group(1))

print('chunks:', len(rows))
print('cursor  proc  wall   attn   gdn   mlp   attn/proc  attn/(cursor+proc)')
for r in rows:
    vis = r['cursor']+r['proc']//2
    print('%6d %5d %7.1f %7.1f %6.1f %6.1f   %8.4f   %8.5f' % (
        r['cursor'], r['proc'], r['wall'], r['attn'], r['gdn'], r['mlp'],
        r['attn']/r['proc'], r['attn']/(vis*r['proc'])*1e6))
# linear fit attn = a*vis + b  (vis = cursor + proc/2)
import statistics
pts=[(r['cursor']+r['proc']/2.0, r['attn']) for r in rows if r['attn']>0]
n=len(pts); sx=sum(p[0] for p in pts); sy=sum(p[1] for p in pts)
sxx=sum(p[0]**2 for p in pts); sxy=sum(p[0]*p[1] for p in pts)
a=(n*sxy-sx*sy)/(n*sxx-sx*sx); b=(sy-a*sx)/n
print()
print('linear fit attn = %.6f ms/token * vis + %.1f ms' % (a,b))
# residual analysis per chunk
print()
print('chunk  vis      attn   pred    resid%%')
for r in rows:
    if r['attn']<=0: continue
    vis=r['cursor']+r['proc']/2.0
    pred=a*vis+b
    print('%5d %7.0f %8.1f %8.1f %+7.1f' % (r['cursor'], vis, r['attn'], pred, (r['attn']-pred)/pred*100))
print()
print('gdn total %.0f ms (avg %.1f/chunk), mlp total %.0f (avg %.1f)' % (
    sum(r['gdn'] for r in rows), statistics.mean(r['gdn'] for r in rows),
    sum(r['mlp'] for r in rows), statistics.mean(r['mlp'] for r in rows)))
print('wall total %.0f ms; sum of dst-chunks wall %.0f' % (sum(r['wall'] for r in rows), sum(r['wall'] for r in rows)))
