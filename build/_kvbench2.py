import io, json, sys, time, http.client

port = 18200
task_file = sys.argv[1] if len(sys.argv) > 1 else "tasks_long.txt"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 16
label = sys.argv[3] if len(sys.argv) > 3 else "long"

lines = io.open(task_file, encoding="utf-8", errors="replace").read().split("\n")
body = [l for l in lines if not l.startswith("###ID")]
text = "\n".join(body)

payload = {
    "messages": [{"role": "user", "content": text}],
    "max_tokens": max_tokens,
    "temperature": 0.0,
    "top_k": 1,
    "stream": False,
    "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
c = http.client.HTTPConnection("127.0.0.1", port, timeout=7200)
t0 = time.time()
c.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
          headers={"Content-Type": "application/json"})
r = c.getresponse()
raw = r.read().decode("utf-8", "replace")
wall = time.time() - t0
if r.status != 200:
    print("[bench] %s HTTP %d: %s" % (label, r.status, raw[:300]))
    sys.exit(2)
out = json.loads(raw)
usage = out.get("usage", {}) or {}
tim = out.get("timings", {}) or {}
print("[bench] %s chars=%d prompt_tokens=%s completion=%s wall=%.2fs" % (
    label, len(text), usage.get("prompt_tokens"), usage.get("completion_tokens"), wall))
if tim:
    for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n",
              "predicted_ms", "predicted_per_second"):
        if k in tim:
            print("   %-22s %s" % (k, tim[k]))
msg = (out.get("choices") or [{}])[0].get("message") or {}
print("   content=%r" % (msg.get("content") or "")[:100])
print("   reasoning=%r" % (msg.get("reasoning_content") or "")[:100])
