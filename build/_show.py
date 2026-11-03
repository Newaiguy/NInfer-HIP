
import sys
sys.stdout.reconfigure(encoding='utf-8')
path = sys.argv[1]
with open(path,'rb') as f: raw = f.read()
txt = raw.decode('utf-8', errors='replace')
for line in txt.splitlines():
    if line.startswith(('[mini]','[gguf','[rmsnorm','[simt','[attn','[prompt-','[wmma','[kvdump','[small-t','[ggml')): continue
    print(line)
