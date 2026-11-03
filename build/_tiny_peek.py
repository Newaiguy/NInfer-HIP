import sys
t=open(r'D:\ninfer-hip-migrate\build\_tiny.txt',encoding='utf-8',errors='replace').read()
i=t.find('===REASONING')
j=t.find('===END')
print('idx',i,j)
print(repr(t[i:j])[:900] if i>=0 else repr(t[:600]))