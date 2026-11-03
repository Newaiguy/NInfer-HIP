import sys
d=open('build/_int4_128k.txt','rb').read().decode('utf-8',errors='replace')
for enc in ['gbk','cp936','latin-1']:
    try:
        t=d.encode('utf-8',errors='strict').decode(enc)
        print('==',enc,'==')
        print(t[:900])
        break
    except Exception as e:
        print(enc,'fail',e)