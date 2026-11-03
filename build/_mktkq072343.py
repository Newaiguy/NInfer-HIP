
import io
body=io.open('D:/ninfer-hip-migrate/build/p_win4.txt','rb').read().decode('utf-8').rstrip('\n')
lines=body.split('\n')
# drop the trailing instruction lines from raw body (they were for raw completion)
keep=[l for l in lines if not l.startswith('Question:') and l.strip()!='Answer:']
txt='###ID kq4\n'+'\n'.join(keep)+'\nQuestion: What is the secret word? Answer with one word.\n'
io.open('D:/ninfer-hip-migrate/tasks_kq4.txt','wb').write(txt.encode('utf-8'))
print(len(keep))
