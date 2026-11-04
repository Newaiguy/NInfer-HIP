import subprocess, io, os
os.chdir(r"D:\ninfer-hip-migrate")
data = subprocess.run(["git","show","6228c74:"+r"ninfer/src/ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh"],capture_output=True).stdout
open(r"ninfer/src/ops/softmax_attention/dense/causal_cache/prompt_bf16_wmma.cuh","wb").write(data)
print("bytes", len(data))