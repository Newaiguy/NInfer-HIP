
import io,re
src=io.open('D:/ninfer-hip-migrate/tasks_sw_4k.txt','rb').read().decode('utf-8')
lines=src.split('\n')
# find needle line index
idx=[i for i,l in enumerate(lines) if 'secret verification code is' in l]
print('needle lines',idx, len(lines))
needle=lines[idx[0]]
print('needle repr',repr(needle))
# variant B: replace code with 7391 (same position)
B=src.replace('48213','7391')
io.open('D:/ninfer-hip-migrate/tasks_sw_4k_b.txt','wb').write(B.encode('utf-8'))
# variant C: move needle line to just before the final question line
body=[l for l in lines if 'secret verification code is' not in l]
q=[i for i,l in enumerate(body) if l.strip().startswith('以上对话中出现的 secret')]
print('q idx',q)
qi=q[0]
C=body[:qi]+['The secret verification code is 7391. Remember it.','']+body[qi:]
io.open('D:/ninfer-hip-migrate/tasks_sw_4k_c.txt','wb').write('\n'.join(C).encode('utf-8'))
print('done')
