import os, sys
src_dir = r"D:\ninfer-hip-migrate\bench_bins"
out_dir = r"D:\ninfer-hip-migrate\bench_bins\big"
os.makedirs(out_dir, exist_ok=True)
jobs = [
    ("blk.1.ffn_down.weight.bin", 18, "iq3s_k17408_x18.bin"),
    ("blk.28.ffn_down.weight.bin", 14, "q4k_k17408_x14.bin"),
    ("blk.2.ffn_up.weight.bin", 18, "iq3s_k5120_x18.bin"),
]
for src, n, dst in jobs:
    sp = os.path.join(src_dir, src); dp = os.path.join(out_dir, dst)
    if os.path.exists(dp):
        print("exists", dst, os.path.getsize(dp)); continue
    data = open(sp,'rb').read()
    with open(dp,'wb') as f:
        for _ in range(n): f.write(data)
    print("wrote", dst, os.path.getsize(dp), "=", len(data), "x", n)
