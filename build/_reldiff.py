import os, difflib
rel = r'D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r4'
name='prompt_bf16_wmma.cuh'
old=None
for root,dirs,files in os.walk(rel):
    if name in files: old=os.path.join(root,name)
cur=None
for root,dirs,files in os.walk(r'D:\ninfer-hip-migrate\ninfer\src'):
    if name in files: cur=os.path.join(root,name)
print('OLD',old); print('CUR',cur)
a=open(old,encoding='utf-8',errors='replace').read().splitlines()
b=open(cur,encoding='utf-8',errors='replace').read().splitlines()
print('lines old=%d cur=%d'%(len(a),len(b)))
d=list(difflib.unified_diff(a,b,'r4','cur',lineterm='',n=2))
print('diff lines',len(d))
print('\n'.join(d[:200]))
