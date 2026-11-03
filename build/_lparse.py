import struct,io
f=open('D:/ninfer-hip-migrate/build/_LA.bin','rb')
n=0;tot=0
while True:
    h=f.read(72)
    if len(h)<72: break
    tag=h[:15].split(b'\x00')[0].decode('utf-8','replace')
    d,lay,t=struct.unpack('<iii',h[60:72])
    f.seek(d*t*2,1); tot+=1
    if tot<=12: print(tot,tag,d,lay,t, d*t*2)
    n+=d*t*2
print('records',tot,'payload',n)