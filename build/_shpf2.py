p='D:/ninfer-hip-migrate/build/_PF2_48.txt'
t=open(p,encoding='utf-8',errors='replace').read()
ls=t.splitlines()
keep=[l for l in ls if ('prof' in l.lower() or 'mixer' in l.lower() or l.startswith('===') or 'ms' in l and 'dec' in l.lower())]
print(chr(10).join(keep[:120]))