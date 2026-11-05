
p=r"D:\ninfer-hip-migrate\tasks_fw96k.txt"
txt=open(p,"r",encoding="utf-8",errors="replace").read()
lines=txt.split("\n",1)
body=lines[1]
part=body[:int(len(body)*0.55)]
out="###ID fw150k\n"+body+"\n\n"+part+"\n"
open(r"D:\ninfer-hip-migrate\tasks_fw150k.txt","w",encoding="utf-8",newline="").write(out)
print("markers",out.count("###ID"),"chars",len(out))
