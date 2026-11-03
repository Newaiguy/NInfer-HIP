import urllib.request, os, sys, time, threading
url = "https://hf-mirror.com/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3/resolve/main/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
final = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
total = 15017456896
base = os.path.getsize(final) if os.path.exists(final) else 0
print("base bytes:", base, "/", total, flush=True)
if base >= total:
    print("ALREADY COMPLETE"); sys.exit(0)
N = 4
remain = total - base
step = (remain + N - 1) // N
segs = []
for i in range(N):
    lo = base + i * step
    hi = min(base + (i+1) * step, total)
    if lo >= hi: continue
    segs.append((i, lo, hi, final + f".seg{i}"))
print("segs:", [(s[0], s[2]-s[1]) for s in segs], flush=True)
lock = threading.Lock()
state = {"live": True, "tot": 0, "errs": 0}
def worker(seg):
    i, lo, hi, part = seg
    if os.path.exists(part): have = os.path.getsize(part)
    else: have = 0
    cur = lo + have
    while cur < hi and state["live"]:
        req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Range":f"bytes={cur}-{hi-1}"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp, open(part, "ab") as f:
                while True:
                    b = resp.read(1<<20)
                    if not b: break
                    f.write(b); cur += len(b)
                    with lock: state["tot"] += len(b)
        except Exception as e:
            with lock: state["errs"] += 1
            if state["errs"] > 50:
                with lock: state["live"] = False
                print(f"\nseg{i} too many errors: {str(e)[:100]}", flush=True)
                return
            time.sleep(2)
threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in segs]
t0 = time.time()
for t in threads: t.start()
while any(t.is_alive() for t in threads):
    time.sleep(8)
    with lock:
        tot = state["tot"]; errs = state["errs"]
    mbps = tot/1e6/max(time.time()-t0,0.1)
    print(f"D {tot/1e9:.2f}/{remain/1e9:.2f} GB {mbps:.1f} MB/s errs={errs}", flush=True)
for t in threads: t.join()
# merge
print("merging...", flush=True)
with open(final, "r+b") as out:
    for (i, lo, hi, part) in segs:
        with open(part, "rb") as p:
            out.seek(lo)
            while True:
                b = p.read(1<<20)
                if not b: break
                out.write(b)
print("done final size:", os.path.getsize(final), flush=True)
