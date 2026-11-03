import re
p=r'D:\ninfer-hip-migrate\build_nordc\ops_softmax_attention_dense_causal_cache_decode_t1_wmma_launch.cu.o'
b=open(p,'rb').read()
for m in re.finditer(rb'vgpr_count:\s*(\d+)',b):
    seg=b[max(0,m.start()-700):m.start()+900].decode('utf-8','replace')
    name=re.search(r'\.name:\s*([A-Za-z0-9_]+)',seg)
    sg=re.search(r'sgpr_count:\s*(\d+)',seg)
    priv=re.search(r'private_segment_fixed_size:\s*(\d+)',seg)
    grp=re.search(r'group_segment_fixed_size:\s*(\d+)',seg)
    mf=re.search(r'max_flat_workgroup_size:\s*(\d+)',seg)
    print(name.group(1) if name else '?', 'VGPR',m.group(1),'SGPR',sg.group(1) if sg else '?','priv',priv.group(1) if priv else '?','grp',grp.group(1) if grp else '?','maxflat',mf.group(1) if mf else '?')
