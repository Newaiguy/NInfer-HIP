p=r'D:\ninfer-hip-migrate\build\_poem.txt'
t=open(p,encoding='utf-8',errors='replace').read()
a=t.find('===REASONING'); b=t.find('===END')
print('END line:', repr(t[b:b+120]))
print('--- reasoning tail 700 ---')
print(t[b-700:b])
print('--- after END ---')
print(repr(t[b+120:b+400]))