import re
d = open('build/_dbg30k_dw2.txt','rb').read().decode('utf-8','replace')
cur = {}
for ln in d.splitlines():
    m = re.search(r'\[mtp-dbg\] (\S+):(.*)', ln)
    if m:
        cur.setdefault(m.group(1), []).append([int(v) for v in m.group(2).split()])
keys=['verify_ids','cache_positions','rope_positions','ingress.drafts','ingress.extents','post-verify.target_tokens','post-verify.accepted','post-verify.anchors','post-verify.licensed_counts','post-prepare.next_extents']
for i in range(min(8, len(cur['verify_ids']))):
    print('--- round', i)
    for k in keys:
        if k in cur: print('   ', k, cur[k][i])
