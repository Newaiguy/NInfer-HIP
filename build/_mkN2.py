import io,sys,re
# build truncation corpora from the 32K task file
src=r'D:/ninfer-hip-migrate/tasks_long.txt'
raw=io.open(src,encoding='utf-8').read().replace('\r\n','\n')
lines=raw.split('\n')
hdr=lines[0]
body=[l for l in lines[1:] if not l.startswith('#')]
txt='\n'.join(body)
for n_tok in [int(x) for x in sys.argv[1:]]:
    n_chars=int(n_tok*2.76)
    cut=txt[:n_chars]
    # cut at newline so we do not split a line
    cut=cut[:cut.rfind('\n')] if '\n' in cut else cut
    out='D:/ninfer-hip-migrate/tasks_%dtok.txt'%n_tok
    with io.open(out,'w',encoding='utf-8',newline='\n') as f:
        f.write('###ID t%d\n'%n_tok+cut+'\n')
    print(out,len(cut))
