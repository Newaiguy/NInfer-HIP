
import io
body=io.open('D:/ninfer-hip-migrate/build/p_win4.txt','rb').read().decode('utf-8').rstrip('\n')
V={
 'A': body+'\nAnswer:',
 'B': body+'\nAnswer:\n<|im_start|>assistant\n',
 'C': body+'\n<|im_end|>\n<|im_start|>assistant\n',
 'D': '<|im_start|>user\n'+body+'\n<|im_end|>\n<|im_start|>assistant\n',
 'E': body+'\nAnswer:\n<|im_end|>\n',
}
for k,v in V.items():
    io.open('D:/ninfer-hip-migrate/build/p_t%s.txt'%k,'wb').write(v.encode('utf-8'))
print(list(V.keys()))
