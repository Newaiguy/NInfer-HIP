import io
src='tasks_128k.txt'
d=io.open(src,encoding='utf-8').read()
i=d.find('\n')
head=d[:i+1]
body=d[i+1:]
target=176000
out=head
while len(out.encode('utf-8'))<target: out+=body
while len(out.encode('utf-8'))>target: out=out[:-1]
io.open('tasks_64k.txt','w',encoding='utf-8',newline='').write(out)
print(len(out.encode('utf-8')))