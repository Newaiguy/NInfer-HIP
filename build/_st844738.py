
import io,re
def strs(p):
    b=io.open(p,'rb').read()
    out=set()
    for m in re.finditer(rb'NINFER_[A-Z0-9_]{3,32}',b):
        out.add(m.group(0).decode())
    return out
a=strs('D:/ninfer-hip-migrate/build/engineA.exe')
c=strs('D:/ninfer-hip-migrate/build/ninfer_mini_nordc.exe')
print('engineA',len(a),'nordc',len(c))
print('only nordc:',sorted(c-a))
print('only A    :',sorted(a-c))
