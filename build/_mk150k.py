
import io
p=r"D:\ninfer-hip-migrate\tasks_fw96k.txt"
raw=open(p,"rb").read()
print("bytes",len(raw),"lines",raw.count(b"\n"))
txt=raw.decode("utf-8",errors="replace")
cut=int(len(txt)*0.55)
long=txt[:cut]
out=txt+"\n\n"+long+"\n"
open(r"D:\ninfer-hip-migrate\tasks_fw150k.txt","w",encoding="utf-8",newline="").write(out)
print("out bytes",len(out.encode()))
