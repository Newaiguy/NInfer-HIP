import json
import sys
import time
import urllib.request

url = "http://127.0.0.1:8099/v1/chat/completions"
body = {
    "model": "ninfer-qwen3",
    "messages": [{"role": "user", "content": sys.argv[1]}],
    "max_tokens": int(sys.argv[2]) if len(sys.argv) > 2 else 32,
    "stream": True,
}
request = urllib.request.Request(
    url,
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.time()
first = None
chunks = 0
with urllib.request.urlopen(request, timeout=600) as response:
    for raw in response:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if not line:
            continue
        elapsed = time.time() - start
        if first is None:
            first = elapsed
        chunks += 1
        print(f"[{elapsed:7.3f}s] {line[:160]}")
total = time.time() - start
print(f"--- chunks={chunks} first_byte={first:.3f}s total={total:.3f}s")
