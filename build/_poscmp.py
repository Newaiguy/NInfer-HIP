import io
for tag in ('a', 'b'):
    d = [l.rstrip() for l in io.open('build/_pz_%s.txt' % tag, encoding='utf-8', errors='replace')]
    print('---', tag)
    for l in d:
        if '[pdbg-pos]' in l or '[pdbg]' in l:
            print('   ', l)
