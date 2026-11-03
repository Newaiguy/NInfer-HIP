
import io
for f in ('tasks_needle.txt','tasks_needle_21k.txt','tasks_needle_1k.txt'):
    t=io.open('D:/ninfer-hip-migrate/'+f,encoding='utf-8').read()
    print('==',f,len(t))
    print(repr(t[:400]))
    print('...TAIL:',repr(t[-500:]))
