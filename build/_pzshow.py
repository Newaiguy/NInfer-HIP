import io
for tag in ('a', 'b'):
    d = [l.rstrip() for l in io.open('build/_pz_%s.txt' % tag, encoding='utf-8', errors='replace')]
    keys = [l for l in d if ('[pdbg]' in l or '[mt-path]' in l or '[attn-route]' in l or '===IDS' in l or 'finish=' in l)]
    print('---', tag, len(d), 'lines')
    for l in keys[:24]:
        print('   ', l)
