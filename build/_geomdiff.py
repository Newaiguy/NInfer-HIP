import re, sys, collections
LB = re.compile(r'hipLaunchKernel \( (?:0x)?[0-9A-Fa-f]+, \{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}, \{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)')
DU = re.compile(r'duration: (\d+) us')
def parse(path):
    cnt = collections.Counter(); tim = collections.Counter(); cur = None
    for line in open(path, 'r', encoding='utf-16', errors='replace'):
        m = LB.search(line)
        if m:
            v = [int(x) for x in m.groups()]
            cur = (v[0], v[1], v[3]); cnt[cur] += 1; continue
        m = DU.search(line)
        if m and cur is not None:
            tim[cur] += int(m.group(1)); cur = None
    return cnt, tim
ca, ta = parse(sys.argv[1]); cb, tb = parse(sys.argv[2])
print('%-24s %8s %8s | %10s %10s' % ('(gridX,gridY,blockX)', 'old6#', 'cur#', 'old6 us', 'cur us'))
for k in sorted(set(ca)|set(cb), key=lambda k: -(ta[k]+tb[k]))[:22]:
    print('%-24s %8d %8d | %10d %10d' % (str(k), ca[k], cb[k], ta[k], tb[k]))
print('TOTAL launches %d / %d   time %d / %d us' % (sum(ca.values()), sum(cb.values()), sum(ta.values()), sum(tb.values())))
