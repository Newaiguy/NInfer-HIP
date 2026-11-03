p='D:/ninfer-hip-migrate/ninfer/src/ops/softmax_attention/dense/causal_cache/decode_t1_simt.cuh'
src=open(p,encoding='utf-8').read()
open(p+'.bak_perf5_20261030','w',encoding='utf-8',newline='').write(src)
new=open('D:/ninfer-hip-migrate/build/_newloop.cu.txt',encoding='utf-8').read()
i=src.index('    __shared__ float s_batch[QR][Warps];')
tail=chr(10)+'}'+chr(10)+chr(10)+'} // namespace ninfer::ops'
j=src.index(tail)
out=src[:i]+new+src[j:]
open(p,'w',encoding='utf-8',newline='').write(out)
print('spliced',i,j,len(src),len(out))