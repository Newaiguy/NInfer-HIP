import io,sys
for f in sys.argv[1:]:
    p='D:/ninfer-hip-migrate/build/'+f
    try:
        t=io.open(p,encoding='utf-8',errors='replace').read()
    except Exception as e:
        print('MISS',f,e); continue
    print('==== '+f+' len='+str(len(t))+' ====')
    print(t[-2200:])
