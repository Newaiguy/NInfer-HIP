import random
random.seed(23)
pool=["The quarterly report shows steady growth across all regions.","Our deployment pipeline now runs entirely on the local cluster.","Memory bandwidth remains the limiting factor for single-stream decoding.","The engineering team reviewed the attention kernel again this morning.","Quantization reduces the footprint at the cost of some numerical precision.","Long context evaluation requires careful needle placement.","The cache stores keys and values in a paged layout.","Prefill throughput depends on how many tokens are processed per chunk.","Speculative decoding trades extra compute for fewer weight reads.","The measurement harness records prefill and decode rates separately."]
lines=["The "+random.choice(pool)+" Entry "+str(i)+"." for i in range(9400)]
lines.insert(len(lines)//2,"Remember this code: K8M2Q9.")
lines.append("Question: What is the code? Answer with one word.")
open('D:/ninfer-hip-migrate/tasks_true128k.txt','w',encoding='utf-8',newline=chr(10)).write('###ID t128k'+chr(10)+chr(10).join(lines)+chr(10))
print('lines',len(lines))
