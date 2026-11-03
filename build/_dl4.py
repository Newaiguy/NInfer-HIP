import urllib.request, os, sys, time, threading
url = "https://hf-mirror.com/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3/resolve/main/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
final = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
total = 15017456896
N = 4
parts = [final + f".part{i}" for i in range(N)]
chunk = (total + N - 1) // N
done_files = [os.path.getsize(p) if os.path.exists(p) else 0 for p in parts]
print("part states:", done_files, "targets:", [chunk] * N)
lock = threading.Lock()
def worker(i):
    start = i * chunk
    have = done_files[i]
    p = parts[i]
    while have < chunk:
        lo = start + have
        hi = min(start + chunk, total) - 1
        req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Range":f"bytes={lo}-{hi}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "ab") as f:
                while True:
                    b = r.read(1<<20)
                    if not b: break
                    f.write(b); have += len(b)
                    with lock:
                        done = sum(lambda: 0, []) if False else 0
        except Exception as e:
            pass
        # fallback: read-by-try loop with sleep
threads = []
for i in range(N):
    t = threading.Thread(target=worker, args=(i,), daemon=True)
    threads.append(t); t.start()
# progress monitor in main thread
t0 = time.time()
while any(t.is_alive() for t in threads):
    sz = [os.path.getsize(p) if os.path.exists(p) else 0 for p in parts]
    tot = sum(sz)
    mbps = tot/1e6/max(time.time()-t0,0.1)
    print(f"\r{tot/1e9:.2f}/{total/1e9:.2f} GB  {mbps:.1f} MB/s  parts={sz}", end="", flush=True)
    time.sleep(10)
for t in threads: t.join()
sz = [os.path.getsize(p) if os.path.exists(p) else 0 for p in parts]
print("\nparts done:", sz, "sum:", sum(sz))
