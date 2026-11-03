
import io,re
for f in ('_M12k','_M32k'):
    t=io.open('D:/ninfer-hip-migrate/build/%s.txt'%f,'rb').read().decode('utf-8','replace')
    L=[l for l in t.splitlines() if l.startswith('[mtp-diag]')]
    acc=sum(int(re.search(r'accepted=(\d+)',l).group(1)) for l in L)
    nxt=sum(int(re.search(r'next=(\d+)',l).group(1)) for l in L)
    cnt=sum(int(re.search(r'count=(\d+)',l).group(1)) for l in L)
    print(f,'rounds',len(L),'accepted',acc,'emitted',nxt,'tokens/round',round(nxt/max(1,len(L)),3),'accept_rate',round(acc/max(1,len(L)),3))
    print(' tail:', [l for l in t.splitlines() if 'decode' in l][-1:])
