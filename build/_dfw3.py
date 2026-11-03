
import struct
p=r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
f=open(p,'rb')
head=f.read(32)
jlen=struct.unpack('<I',head[8:12])[0]
data_start=32+jlen
f.seek(data_start)
print("data first bytes", f.read(8))
base=data_start+3376095232
def rd(off,n=32):
    f.seek(base+off); return f.read(n)
def f16(b):
    return struct.unpack('<%de'%(len(b)//2), b)
print("q scales", [round(x,4) for x in f16(rd(31457280,32))])
print("k scales", [round(x,4) for x in f16(rd(32768000,32))])
print("v scales", [round(x,4) for x in f16(rd(33095680,32))])
print("v scales tail", [round(x,4) for x in f16(rd(33423360-32,32))])
print("q code", rd(0,16).hex())
print("v code", rd(26214400,16).hex())
