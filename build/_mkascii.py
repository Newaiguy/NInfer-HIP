
import io
srcs = [r"D:\ninfer-hip-migrate\probe_rebuilt\ARCH_MASTER.md",
        r"D:\ninfer-hip-migrate\probe_rebuilt\ARCH_AMD_GFX12.md",
        r"D:\ninfer-hip-migrate\probe_rebuilt\README_MIGRATION.md"]
buf=[]
for s in srcs:
    try:
        t=open(s,'rb').read().decode('utf-8','replace')
    except Exception as e:
        print('skip',s,e); continue
    for line in t.splitlines():
        if line.startswith('#'): continue
        buf.append(line.strip())
txt=' '.join(buf)
# keep ascii only
txt=''.join(ch if ord(ch)<128 else ' ' for ch in txt)
words=txt.split()
txt=' '.join(words)
print('chars',len(txt),'words',len(words))
out="###ID ascii\n"+txt[:40000]+"\n"
open(r"D:\ninfer-hip-migrate\tasks_ascii.txt","wb").write(out.encode('utf-8'))
print('wrote')
