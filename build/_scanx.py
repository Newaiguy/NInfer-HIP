import sys
p=r'D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe'
b=open(p,'rb').read()
for k in [b'NINFER_ATTN_XCHECK', b'NINFER_DECODE_WMMA', b'[xchk]']:
    print(k.decode(), b.find(k))
print('size', len(b))