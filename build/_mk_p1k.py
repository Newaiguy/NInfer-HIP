import io, os
words = ("the quick brown fox jumps over the lazy dog while the engine pipelines tokens through sixty four transformer layers "
         "and every layer reads a slice of eleven point seven gigabytes of quantized weights from device memory ").split()
out = []
n = 0
while n < 1000:
    out.append(" ".join(words))
    n += len(words)
txt = " ".join(out)
with io.open(r"D:\ninfer-hip-migrate\tasks_p1k.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("###ID p1k\n" + txt + "\n")
print("chars", len(txt), "approx tokens", len(txt)//4)
