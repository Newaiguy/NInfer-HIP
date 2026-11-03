import os, time, sys
tg = {
 "build":  r"D:\ninfer-hip-migrate\build\infer_mini_nordc.exe",
 "temp":   r"C:\Users\pc\AppData\Local\Temp\zzw_engine.exe",
 "gdrive": r"G:\Qwen3-27B-Deploy\zzw_engine.exe",
 "ctl":    r"D:\ninfer-hip-migrate\build\_t_ctl_200m.bin",
}
for i in range(36):
    ts = time.strftime("%H:%M:%S")
    row = []
    for k, p in tg.items():
        try:
            st = os.stat(p)
            row.append("%s=OK(%d)" % (k, st.st_size))
        except Exception as e:
            row.append("%s=MISS" % k)
    print(ts + " " + " ".join(row), flush=True)
    time.sleep(10)
