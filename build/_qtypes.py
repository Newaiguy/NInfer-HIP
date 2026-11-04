
import os,subprocess,collections
BIN=r"D:\ninfer-hip-migrate\build"
env=dict(os.environ); env["PATH"]="C:\\Program Files\\AMD\\ROCm\\7.2\\bin;"+env["PATH"]
env["NINFER_VECTOR_CHECK"]="1"
p=subprocess.run([os.path.join(BIN,"infer_mini_nordc.exe"),
                  r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer",
                  "--tasks",r"D:\ninfer-hip-migrate\tasks_long.txt","--ctx","16384","--max-new","3","--kv","rk4v4-e8"],
                 capture_output=True,text=True,env=env,cwd=BIN,errors="replace")
lines=[l for l in p.stderr.splitlines() if l.startswith("[vec]")]
print("vec calls:",len(lines))
c=collections.Counter()
for l in lines:
    rows=l.split("rows=")[1].split()[0]; qt=l.split("qtype=")[1].split()[0]
    c[(int(rows),int(qt))]+=1
for k,v in c.most_common(14): print("rows=%-6d qtype=%-3d  x%d"%(k[0],k[1],v))
