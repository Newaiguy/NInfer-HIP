import glob
for p in sorted(glob.glob('D:/ninfer-hip-migrate/build/_GL_*.txt')):
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    i=t.find('generate:')
    seg=t[i:] if i>=0 else t
    lines=[l for l in seg.splitlines() if l.strip() and not l.startswith(('llama','load','main','print_info','init','llm_','srv','common_','ggml','graph','encode','decode','sampling','generate:'))]
    print(p.split('_GL_')[-1].ljust(10),'|',(' / '.join(lines[:3]))[:120])