
import os, hashlib, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
rel = r'D:\ninfer-hip-migrate\releases'
def h(p):
    try:
        with open(p,'rb') as f: return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception: return 'ERR'
def index(root):
    m = {}
    for dp,dn,fn in os.walk(root):
        for f in fn:
            full = os.path.join(dp,f)
            m[os.path.relpath(full, root).replace(os.sep,'/')] = h(full)
    return m
dirs = [x for x in os.listdir(rel) if os.path.isdir(os.path.join(rel,x))]
idx={}
for d in dirs:
    p = os.path.join(rel,d)
    v = os.path.join(p,'VERSION.txt')
    vt=''
    if os.path.exists(v):
        t=open(v,encoding='utf-8',errors='replace').read()
        for line in t.splitlines():
            if '2026' in line or 'gfx' in line: vt += line.strip()[:80]+' ; '
    src = os.path.join(p,'src','infer')
    n = len(index(src)) if os.path.isdir(src) else -1
    if n>=0: idx[d]=index(src)
    print('##', d, '| files=', n, '|', vt[:160])
names=sorted(idx)
for i in range(len(names)-1):
    a,b=names[i],names[i+1]
    diff=[k for k in idx[b] if k in idx[a] and idx[a][k]!=idx[b][k]]
    onlyb=[k for k in idx[b] if k not in idx[a]]
    print('=== %s -> %s : changed=%d new=%d' % (a,b,len(diff),len(onlyb)))
    for k in diff[:80]: print('   ~',k)
