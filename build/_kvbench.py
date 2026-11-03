# Compare kvmem against our engine on the SAME corpus text.
import io, json, sys, time, urllib.request

port = 18200
task_file = sys.argv[1] if len(sys.argv) > 1 else r"D:/ninfer-hip-migrate/tasks_long.txt"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 16
label = sys.argv[3] if len(sys.argv) > 3 else "long"

lines = io.open(task_file, encoding="utf-8", errors="replace").read().split("\n")
body = [l for l in lines if not l.startswith("###ID")]
text = "\n".join(body)

payload = json.dumps({
    "prompt": text,
    "max_tokens": max_tokens,
    "temperature": 0.0,
    "top_k": 1,
    "stream": False,
    "cache_prompt": False,
}).encode("utf-8")

req = urllib.request.Request(
    "http://127.0.0.1:%d/v1/completions" % port,
    data=payload, headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read().decode("utf-8"))
except Exception as e:
    print("[bench] %s REQUEST FAILED: %r" % (label, e))
    sys.exit(2)
wall = time.time() - t0
usage = out.get("usage", {}) or {}
pt = usage.get("prompt_tokens", 0)
ct = usage.get("completion_tokens", 0)
tim = out.get("timings", {}) or {}
print("[bench] %s chars=%d prompt_tokens=%s gen=%s wall=%.2fs" % (label, len(text), pt, ct, wall))
if tim:
    for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n",
              "predicted_ms", "predicted_per_second"):
        if k in tim:
            print("   %-22s %s" % (k, tim[k]))
txt = (out.get("choices") or [{}])[0].get("text", "")
print("   sample: %r" % txt[:120])
