import os
p=r'D:\ninfer-hip-migrate\chat'
print('exists',os.path.isdir(p))
for n in sorted(os.listdir(p)):
    fp=os.path.join(p,n)
    print(' ',n,os.path.getsize(fp))