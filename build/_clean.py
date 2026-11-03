import os
p=r'D:\ninfer-hip-migrate\chat'
for n in ['_in.txt','_in2.txt','_test.py','_test2.py','ninfer-chat.log']:
    fp=os.path.join(p,n)
    if os.path.isfile(fp):
        os.remove(fp); print('removed',n)
print('left:',sorted(os.listdir(p)))