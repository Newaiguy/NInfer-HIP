import io,sys,re
for f in sys.argv[1:]:
    p='D:/ninfer-hip-migrate/build/'+f
    try:
        t=io.open(p,encoding='utf-8',errors='replace').read()
    except Exception as e:
        print('MISS',f,e); continue
    print('==== '+f+' ====')
    # task bodies
    for m in re.finditer(r'===TASK (\S+)===\n(.*?)===IDS', t, re.S):
        body=m.group(2).strip()
        print('[body]',repr(body[:300]))
    for m in re.finditer(r'===END (\S+)=== (.*)', t):
        print('[end]',m.group(2).strip()[:200])
    acc=re.findall(r'\[mtp-diag\][^\n]*', t)
    if acc:
        print('[diag count]',len(acc))
        print('[diag tail]',acc[-6:])
