import glob,re
for p in sorted(glob.glob('D:/ninfer-hip-migrate/build/_T_*.txt')):
    t=open(p,'r',encoding='utf-8',errors='replace').read()
    if 'cp' not in t and '===TASK' not in t: continue
    ss=re.findall(r'\[simt-splits\][^\n]*',t)
    rt=re.findall(r'\[attn-route\][^\n]*',t)
    task=re.search(r'===TASK (\w+)',t)
    print(p.split('_T_')[-1].ljust(14), (task.group(1) if task else '?').ljust(8), 'splits:', (ss[0] if ss else 'none'), '| route:', (rt[0] if rt else 'none'))