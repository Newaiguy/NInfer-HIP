
p=r"D:\ninfer-hip-migrate\build\_dfpb9.txt"
t=open(p,encoding='utf-8',errors='replace').read()
lines=[l for l in t.splitlines() if l.startswith('[trunk]') or l.startswith('[wkv]') or 'finish=' in l]
print("\n".join(lines[:12]))
