import re
import glob
files=sorted(glob.glob('D:/ninfer-hip-migrate/build/_G_*.txt'))
for p in files:
    n=p.split('_G_')[-1]
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    ls=t.splitlines()
    fin=[l for l in ls if 'finish=' in l]
    keep=[l for l in ls if not re.match(r'^\s*\[(mini|gguf-dev|attn-route|simt-splits|rmsnorm-ptr|mtp-diag|kvdump|dbg|pdbg|addr|simt-dbg|simt-peek)', l)]
    body=chr(10).join(keep).strip()
    # first non-empty line after ===TASK
    ans=''
    if '===TASK' in body:
        seg=body.split('===TASK')[1]
        for line in seg.splitlines()[1:]:
            if line.strip() and not line.startswith('==='):
                ans=line.strip()[:60]; break
    print(n.ljust(12), '|', ans.ljust(45), '|', (fin[-1].split('---')[-1].strip() if fin else 'NA'))