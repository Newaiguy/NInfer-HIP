
import re
p = 'build/_i4_32k_prof.txt'
t = open(p,'rb').read().decode('utf-8','replace')
lines = t.splitlines()
rows=[]
cur=None
for l in lines:
    m = re.match(r'.*\[prof\].*cursor=(\d+).*', l)
    if 'cursor' in l:
        cur = l
    # collect blocks: total/mixer-attn/mixer-gdn/mlp
rows=[]
blk=[]
for l in lines:
    if '[prof]' in l:
        blk.append(l)
# print raw prof lines count
print('total prof lines:', len(blk))
for l in blk[:6]: print(l[:160])
print('...')
for l in blk[-12:]: print(l[:160])
