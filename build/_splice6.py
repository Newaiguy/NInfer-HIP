p='D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh'
s=open(p,encoding='utf-8').read()
open(p+'.bak_perf6_head','w',encoding='utf-8',newline='').write(s)
head=open('D:/ninfer-hip-migrate/build/_unroll_head.txt',encoding='utf-8').read()
L=chr(10)
anchor='    for (int key = split_start + warp; key < split_end; key += Warps) {'
assert s.count(anchor)==1
s=s.replace(anchor, head.rstrip(L))
tail='    }'+L+L+'    if (lane == 0) {'
assert s.count(tail)==1, s.count(tail)
s=s.replace(tail, '    }'+L+'    }'+L+L+'    if (lane == 0) {')
open(p,'w',encoding='utf-8',newline='').write(s)
print('unroll spliced, bytes', len(s))