import urllib.request, os, sys, time
url = "https://hf-mirror.com/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3/resolve/main/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
out = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
expect = 15017456896
have = os.path.getsize(out) if os.path.exists(out) else 0
if have >= expect:
    print("ALREADY COMPLETE", have); sys.exit(0)
t0 = time.time()
while have < expect:
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0","Range":f"bytes={have}-"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab") as f:
            while True:
                chunk = r.read(1<<20)
                if not chunk: break
                f.write(chunk); have += len(chunk)
                if int(time.time()-t0) % 20 == 0:
                    mbps = have/1e6/(time.time()-t0)
                    print(f"\r{have/1e9:.2f}/{expect/1e9:.2f} GB  {mbps:.1f} MB/s", end="", flush=True)
    except Exception as e:
        print("\nretry after err:", str(e)[:120], "have", have)
        time.sleep(4)
print("\nDONE", have)
