import sys
p = sys.argv[1]
d = open(p, "rb").read().decode("utf-8", errors="replace")
keep = ("mtp", "IDS", "finish", "attn-route")
for line in d.splitlines():
    if any(k in line for k in keep):
        print(line)
