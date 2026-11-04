
import re
def parse(path):
    s=open(path,'rb').read().decode('utf-16',errors='replace')
    rx=re.compile(r'hipLaunchKernel \(\s*([0-9A-Fa-fx]+),\s*\{(\d+),(\d+),(\d+)\},\s*\{(\d+),(\d+),(\d+)\}')
    out=[]
    for m in rx.finditer(s):
        out.append((int(m.group(2)),int(m.group(5)),m.group(1)))
    return out
a=parse(r'D:\ninfer-hip-migrate\build\_trace2_old6.txt')
b=parse(r'D:\ninfer-hip-migrate\build\_trace2_new.txt')
print('old6 launches',len(a),'new launches',len(b))
def period(x,n=300):
    t=x[-n:]
    for p in range(5,120):
        if all(t[i][:2]==t[i-p][:2] for i in range(p,len(t))):
            return p,t[-p:]
    return None,None
pa,patA=period(a); pb,patB=period(b)
print('old6 period',pa,'new period',pb)
import collections
def show(pat,label):
    print(label,'len',len(pat))
    c=collections.Counter(pat)
    for k,v in c.most_common():
        print('   grid',k[0],'block',k[1],'x',v)
if patA: show(patA,'OLD step')
if patB: show(patB,'NEW step')
print('OLD tail30',[x[:2] for x in a[-30:]])
print('NEW tail30',[x[:2] for x in b[-30:]])
