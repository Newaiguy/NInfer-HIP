import io
def load(f):
    return [l.rstrip() for l in io.open(f, encoding='utf-8', errors='replace')]
A = load('build/_kg_a.txt'); B = load('build/_kg_b.txt')
def pick(d, tag):
    return [l for l in d if tag in l]
for tag in ('[simt-dbg2]', '[simt-smax]', '[simt-upd]', '[simt-k]'):
    a = pick(A, tag); b = pick(B, tag)
    n = min(len(a), len(b))
    diffs = [i for i in range(n) if a[i] != b[i]]
    print(tag, 'lines', len(a), len(b), 'diffs', len(diffs), diffs[:6])
    if diffs:
        i = diffs[0]
        print('   A', a[i])
        print('   B', b[i])
