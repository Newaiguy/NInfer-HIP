import sys
for f in sys.argv[1:]:
    try:
        s=open(f,encoding='utf-8',errors='replace').read()
    except Exception as e:
        print(f,'ERR',e); continue
    print('=====',f,len(s))
    print(s[:800].replace('\n','\u00b6\n'))
