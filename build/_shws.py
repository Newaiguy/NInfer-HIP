import glob,os
for f in sorted(glob.glob('D:/ninfer-hip-migrate/build/_WS_*.txt')):
    t=open(f,encoding='utf-8',errors='replace').read()
    e=[l for l in t.splitlines() if '===END' in l]
    sp=[l for l in t.splitlines() if 'simt-splits' in l]
    print(os.path.basename(f),'|',e[:1],'|',sp[:1].strip())