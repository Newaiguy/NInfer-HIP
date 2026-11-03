p='D:/ninfer-hip-migrate/build/_PF_48.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=[l for l in t.splitlines() if ('prof' in l.lower() or l.startswith('===') or 'attn' in l.lower() or 'mlp' in l.lower())]
print(chr(10).join(ls[:80]))