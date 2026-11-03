import sys
src = open(r"D:\ninfer-hip-migrate\ids_32768.txt", "rb").read().strip()
parts = src.split()
n = len(parts)
print("source tokens:", n)
# pad/duplicate to 65536 tokens
target = 65536
out = []
i = 0
while len(out) < target:
    out.append(parts[i % n])
    i += 1
with open(r"D:\ninfer-hip-migrate\ids_65536.txt", "wb") as f:
    f.write(b" ".join(out))
print("wrote ids_65536.txt, tokens:", len(out))