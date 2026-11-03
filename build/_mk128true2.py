import sys,subprocess,os,random
MODEL=r"S:\NLP_Qwen\Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"
TOK=r"D:\Qwen3-27B-Deploy-migrate\llama-hip-official\llama-tokenize.exe"
pool=["The quarterly report shows steady growth across all regions.","Our deployment pipeline now runs entirely on the local cluster.","Memory bandwidth remains the limiting factor for single-stream decoding.","The engineering team reviewed the attention kernel again this morning.","Quantization reduces the footprint at the cost of some numerical precision.","Long context evaluation requires careful needle placement.","The cache stores keys and values in a paged layout.","Prefill throughput depends on how many tokens are processed per chunk.","Speculative decoding trades extra compute for fewer weight reads.","The measurement harness records prefill and decode rates separately."]
def gen(n,path,seed=23):
    random.seed(seed)
    lines=["The "+random.choice(pool)+" Entry "+str(i)+"." for i in range(n)]
    lines.insert(len(lines)//2,"Remember this code: K8M2Q9.")
    lines.append("Question: What is the code? Answer with one word.")
    open(path,'w',encoding='utf-8',newline=chr(10)).write('###ID t128k'+chr(10)+chr(10).join(lines)+chr(10))
    return len(lines)
def count(path):
    r=subprocess.run([TOK,"-m",MODEL,"-f",path,"--ids","--no-bos","--log-disable"],capture_output=True,text=True,encoding='utf-8',errors='replace')
    txt=r.stdout+" "+r.stderr
    import re
    nums=re.findall(r"\b\d{2,6}\b",txt)
    return len(nums), txt[:200]
n=7500
gen(n,'D:/ninfer-hip-migrate/build/_tmp128.txt')
c,_=count('D:/ninfer-hip-migrate/build/_tmp128.txt')
print("lines",n+2,"tokens",c)
per=c/(n+2)
target=126500
new=int(round((target-25)/per))
print("per-line",round(per,3),"-> lines",new)
gen(new,'D:/ninfer-hip-migrate/tasks_true128k.txt')
c2,_=count('D:/ninfer-hip-migrate/tasks_true128k.txt')
print("final lines",new+2,"tokens",c2)
