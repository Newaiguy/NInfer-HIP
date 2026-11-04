
import struct, subprocess, os, re
p=r'D:\ninfer-hip-migrate\build\cur_hipfat.bin'
d=open(p,'rb').read()
MAG=b'\x7fELF'
offs=[i for i in range(0,len(d)-4) if d[i:i+4]==MAG]
# refine: valid ELF64 headers
objs=[]
for o in offs:
    if o+64>len(d): continue
    if d[o+4]!=2 or d[o+5]!=1: continue
    shoff=struct.unpack_from('<Q',d,o+0x28)[0]
    shentsize=struct.unpack_from('<H',d,o+0x3A)[0]
    shnum=struct.unpack_from('<H',d,o+0x3C)[0]
    if shnum==0 or shentsize==0: continue
    end=shoff+shentsize*shnum
    if end>len(d)-o: continue
    objs.append((o,o+end))
print("objs",len(objs))
pat=b'_ZN6ninfer3ops4gguf6detail3vec6kernelIL9ggml_type21ELi1ELb0ELi5120EEEvNS2_7VecArgsE'
hits=[i for i,(a,b) in enumerate(objs) if pat in d[a:b]]
print("iq3s objs",hits)
outdir=r'D:\ninfer-hip-migrate\build\objs_cur'
os.makedirs(outdir,exist_ok=True)
for i in hits:
    a,b=objs[i]
    fn=os.path.join(outdir,'iq3s_%d.o'%i)
    open(fn,'wb').write(d[a:b])
    print(fn,b-a)
