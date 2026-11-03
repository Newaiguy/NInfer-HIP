
import io
AFTER=[0,1,2,3,4,6,8,12]
for a in AFTER:
    s=io.open('D:/ninfer-hip-migrate/build/p_win%d.txt'%a,'rb').read().decode('utf-8')
    txt='<|im_start|>user\n'+s.rstrip('\n')+'\n<|im_end|>\n<|im_start|>assistant\n'
    io.open('D:/ninfer-hip-migrate/build/p_wt%d.txt'%a,'wb').write(txt.encode('utf-8'))
print('built')
