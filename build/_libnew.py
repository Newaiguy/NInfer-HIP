import os,struct,glob,datetime
d=r"D:\ninfer-hip-migrate\build\_gz"
for p in sorted(glob.glob(os.path.join(d,"*"))):
    b=open(p,"rb").read(8)
    if len(b)<8: continue
    ts=struct.unpack("<I",b[4:8])[0]
    dt=datetime.datetime.utcfromtimestamp(ts)
    if dt >= datetime.datetime(2026,11,1):
        print(dt.strftime("%m-%d %H:%M"), os.path.basename(p))
