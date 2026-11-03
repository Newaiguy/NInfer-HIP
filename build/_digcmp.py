import os,hashlib,glob
GZ=r'D:\ninfer-hip-migrate\build\_gz'
OUT=r'D:\ninfer-hip-migrate\build_nordc'
def h(p):
    d=bytearray(open(p,'rb').read())
    if len(d)>8: d[4:8]=b'\x00\x00\x00\x00'
    return hashlib.sha256(bytes(d)).hexdigest()[:16], len(d)
same=[];diff=[];miss=[]
for p in sorted(glob.glob(os.path.join(GZ,'*'))):
    n=os.path.basename(p); q=os.path.join(OUT,n)
    if not os.path.exists(q): miss.append(n); continue
    a,la=h(p); b,lb=h(q)
    (same if a==b else diff).append((n,la,lb))
print('same=%d diff=%d miss=%d'%(len(same),len(diff),len(miss)))
print('--- DIFF ---')
for n,la,lb in diff: print('%-70s gz=%8d new=%8d'%(n,la,lb))
print('--- MISS ---')
for n in miss: print(n)