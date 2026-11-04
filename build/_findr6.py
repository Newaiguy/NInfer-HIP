import os, shutil
root = r"D:\ninfer-hip-migrate\releases"
found = None
for d, _, fs in os.walk(root):
    if "ggml_bridge_vec.cuh" in fs and ("pre-r6" in d or "pre-r5" in d):
        found = os.path.join(d, "ggml_bridge_vec.cuh")
        break
print("FOUND", found)
if found:
    shutil.copy(found, r"D:\ninfer-hip-migrate\build\r6_vec.cuh")
    print("COPIED")