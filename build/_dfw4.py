
import io
p=r"D:\ninfer-hip-migrate\build\_dfpb9.txt"
try:
    t=open(p,encoding='utf-8',errors='replace').read()
except Exception as e:
    print("ERR",e); t=""
lines=[l for l in t.splitlines() if l.startswith('[trunk]') or l.startswith('[wkv]') or 'IDS' in l or 'finish=' in l or 'error' in l]
print("\n".join(lines[:40]))
print("...")
print("\n".join(lines[-12:]))
