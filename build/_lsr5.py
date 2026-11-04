import os
base=r"D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r5"
for root,dirs,files in os.walk(base):
    depth=root[len(base):].count(os.sep)
    if depth>3: dirs[:]=[]
    print(root, len(files))
