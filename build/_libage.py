import os,struct,glob,datetime,collections
d=r"D:\ninfer-hip-migrate\build\_gz"
rows=[]
for p in glob.glob(os.path.join(d,"*")):
    try:
        b=open(p,"rb").read(8)
        if len(b)<8: continue
        ts=struct.unpack("<I",b[4:8])[0]
        rows.append((datetime.datetime.utcfromtimestamp(ts), os.path.basename(p), os.path.getsize(p)))
    except Exception as e:
        pass
c=collections.Counter(r[0].strftime("%Y-%m-%d") for r in rows)
print("members parsed:",len(rows))
for k in sorted(c): print(" ",k,c[k])
print("--- recent (>=2026-10-20) ---")
for dt,n,s in sorted(rows):
    if dt >= datetime.datetime(2026,10,20):
        print(" ",dt.strftime("%m-%d %H:%M"),n,s)
