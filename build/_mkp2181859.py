
import io
def load(p):
    s=io.open(p,'rb').read().decode('utf-8')
    lines=s.split('\n')
    if lines[0].startswith('###'): lines=lines[1:]
    return '\n'.join(lines).strip('\n')
for src,dst in (('tasks_sw_4k.txt','p_sw4k.txt'),('tasks_ben300.txt','p_ben300.txt')):
    body=load('D:/ninfer-hip-migrate/'+src)
    txt='<|im_start|>user\n'+body+'\n<|im_end|>\n<|im_start|>assistant\n'
    io.open('D:/ninfer-hip-migrate/build/'+dst,'wb').write(txt.encode('utf-8'))
    print(dst,len(txt))
