import re,sys
txt=open("build/_route.txt",encoding="utf-8",errors="replace").read()
cur=None
for line in txt.splitlines():
    if line.startswith("===dw"): cur=line.strip("= "); print("\n##",cur); continue
    m=re.search(r"\[attn-route\] width=(\d+) route=(\w+)",line)
    if m: print("  route width=%s -> %s"%(m.group(1),m.group(2)))
    m2=re.search(r"\[mt-path\] tokens=(\d+) splits=(\d+)",line)
    if m2: print("  mt-path tokens=%s splits=%s"%(m2.group(1),m2.group(2)))
    m3=re.search(r"\[mt-batch\] tokens=(\d+) splits=(\d+)",line)
    if m3: print("  mt-batch tokens=%s splits=%s"%(m3.group(1),m3.group(2)))
    if "===END" in line: print("  ",line.strip())
