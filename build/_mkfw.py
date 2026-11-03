import io,os
src='D:/ninfer-hip-migrate/tasks_true128kL.txt'
lines=io.open(src,encoding='utf-8').read().split(chr(10))
tail=[l for l in lines if l.startswith('Question:') or l.startswith('Answer:')]
body=[l for l in lines[1:] if not l.startswith('Question:') and not l.startswith('Answer:')]
BPT=520046/126329.0
for k in (64,80,96,112):
    tok=k*1024
    budget=int(tok*BPT)
    out=[]
    n=0
    for l in body:
        b=len(l.encode('utf-8'))+1
        if n+b>budget: break
        out.append(l); n+=b
    name='fw%dk'%k
    dst='D:/ninfer-hip-migrate/tasks_%s.txt'%name
    txt=chr(10).join(['###ID '+name]+out+tail)+chr(10)
    io.open(dst,'w',encoding='utf-8',newline='\r\n').write(txt)
    print(name,'lines',len(out),'bytes',len(txt.encode('utf-8')),'est_tokens',int(len(txt.encode('utf-8'))/BPT))