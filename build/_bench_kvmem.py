import json, sys, time, urllib.request

PORT = 18200
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

def make_prompt(n_chars):
    # deterministic filler that is not trivially repetitive at token level
    base = ("The quick brown fox jumps over the lazy dog while the engineer inspects "
            "quantization tables, rope frequencies, and KV cache paging strategies. ")
    reps = max(1, n_chars // len(base) + 1)
    return (base * reps)[:n_chars]

def run(n_chars, max_tokens=64, label=""):
    prompt = make_prompt(n_chars)
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read().decode())
    dt = time.time() - t0
    usage = out.get("usage", {})
    print(f"[{label}] chars={len(prompt)} prompt_tokens={usage.get('prompt_tokens')} "
          f"completion_tokens={usage.get('completion_tokens')} wall={dt:.1f}s")
    txt = out["choices"][0]["message"]["content"]
    print(f"[{label}] text={txt[:120]!r}")
    return dt

if __name__ == "__main__":
    chars = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    mt = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    label = sys.argv[3] if len(sys.argv) > 3 else "bench"
    run(chars, mt, label)
