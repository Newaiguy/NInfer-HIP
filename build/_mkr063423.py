
import io
s=io.open('D:/ninfer-hip-migrate/tasks_rec10.txt','rb').read().decode('utf-8')
lines=s.split('\n')
if lines[0].startswith('###'): lines=lines[1:]
body='\n'.join(lines).strip('\n')
txt='<|im_start|>user\n'+body+'\n<|im_end|>\n<|im_start|>assistant\n'
io.open('D:/ninfer-hip-migrate/build/p_rec10.txt','wb').write(txt.encode('utf-8'))
print(len(txt))
