
import struct
p = r'E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf'
f = open(p,'rb')
f.read(4); ver = struct.unpack('<I', f.read(4))[0]
nt = struct.unpack('<Q', f.read(8))[0]; nkv = struct.unpack('<Q', f.read(8))[0]
def rd_str():
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf-8','replace')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',8:'s',9:'arr',10:'Q',11:'q',12:'d'}
sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rd_val(t):
    if t == 8: return rd_str()
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        vals = [rd_val(et) for _ in range(n)]
        return vals if n <= 10 else (vals[:6] + ['...(%d)'%n])
    v = struct.unpack('<'+T[t], f.read(sz[t]))[0]; return v
out = {}
for _ in range(nkv):
    k = rd_str(); t = struct.unpack('<I', f.read(4))[0]; out[k] = rd_val(t)
print('gguf v%d, %d tensors' % (ver, nt))
for k,v in out.items():
    if True:
        print('%-48s %s' % (k, v))