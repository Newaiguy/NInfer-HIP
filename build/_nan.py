import re,sys
for fn in sys.argv[1:]:
    try:
        t=open(fn,'r',encoding='utf-8',errors='replace').read()
    except Exception as e:
        print(fn,'ERR',e); continue
    rows=re.findall(r'\[layer-nan\] layer=(\d+) (\S+) nan=(\d+) maxabs=(\S+)', t)
    print('====',fn,'lines',len(rows))
    for L,tag,nan,mx in rows:
        print(L,tag,nan,mx)
    m=re.search(r'\[end\].*',t)
    print(m.group(0) if m else 'NO END')
