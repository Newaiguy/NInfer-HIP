import re
d = open('build/_dbg30k_dw2.txt','rb').read().decode('utf-8','replace')
lines = d.splitlines()
rounds = []
cur = {}
for ln in lines:
    m = re.search(r'\[mtp-dbg\] (\S+):(.*)', ln)
    if m:
        name, vals = m.group(1), m.group(2).split()
        cur.setdefault(name, []).append([int(v) for v in vals])
print('keys', list(cur.keys()))
print('n ingress.drafts', len(cur.get('ingress.drafts',[])))
print('n target_tokens', len(cur.get('post-verify.target_tokens',[])))
print('n accepted', len(cur.get('post-verify.accepted',[])))
for i in range(min(6, len(cur.get('ingress.drafts',[])))):
    print(i, 'drafts', cur['ingress.drafts'][i], 'targets', cur.get('post-verify.target_tokens',[[None]])[i], 'acc', cur.get('post-verify.accepted',[[None]])[i])
# stats
dr = cur.get('ingress.drafts',[])
tg = cur.get('post-verify.target_tokens',[])
acc = cur.get('post-verify.accepted',[])
n = min(len(dr), len(tg))
k = len(dr[0]) if dr else 0
match0 = match1 = 0
tot = 0
for i in range(n):
    tot += 1
    if dr[i][0] == tg[i][0]: match0 += 1
    if len(tg[i])>1 and dr[i][0] == tg[i][1]: match1 += 1
print('rounds', tot, 'draft0==target0', match0, 'draft0==target1', match1)
if k>1:
    m00=m01=m10=m11=0
    for i in range(n):
        if dr[i][0]==tg[i][0]: m00+=1
        if dr[i][0]==tg[i][1]: m01+=1
        if dr[i][1]==tg[i][1]: m11+=1
        if dr[i][1]==tg[i][2]: m11p=0
    print('d0==t0', m00, 'd0==t1', m01, 'd1==t1', m11)
print('accepted list', [a[0] for a in acc])
