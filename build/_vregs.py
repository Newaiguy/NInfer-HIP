
import re
p=r'D:\ninfer-hip-migrate\build_nordc\ops_softmax_attention_dense_causal_cache_prompt.cu.o'
d=open(p,'rb').read()
def val(i,l):
    b=d[i+l:i+l+3]
    if b[0]==0xcd: return b[1]<<8|b[2]
    if b[0]==0xcc: return b[1]
    if b[0]<0x80: return b[0]
    return None
def get(i,key):
    k=key.encode()
    j=d.find(k,i)
    if j<0: return None
    return val(j,len(k))
rows=[]
for m in re.finditer(rb'\.vgpr_count',d):
    i=m.start()
    back=d[max(0,i-400):i]
    t=re.search(rb'CausalAttentionGeometryILi(\d+)ELi(\d+)ELi(\d+)EEENS0_(\d+)(\w+?)ELb(\d)ELb(\d)ELb(\d)ELb(\d)EEE',back)
    v=val(i,len('.vgpr_count'))
    sp=get(i,'.vgpr_spill_count'); s=get(i,'.sgpr_count'); pr=get(i,'.private_segment_fixed_size')
    if t:
        rows.append([int(t.group(1)),int(t.group(2)),int(t.group(3)),t.group(4).decode()+t.group(5).decode()[:20],t.group(6).decode(),t.group(7).decode(),t.group(8).decode(),t.group(9).decode(),s,v,sp,pr])
seen=set()
for t in rows:
    k=tuple(t[:8])
    if k in seen: continue
    seen.add(k)
    print('QH=%2d KV=%d Grp=%d %-26s f16=%s q4=%s i8=%s i4=%s | sgpr=%2s vgpr=%3s spill=%3s priv=%5s' % tuple(t))
