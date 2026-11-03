import json, os, sys, time, urllib.request

PORT = int(os.environ.get("KV_PORT", "18200"))
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

def load_prompt(path, max_chars=None):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    # drop task markers ("###ID ...") and any line starting with '#'
    body = [ln for ln in lines if not ln.startswith("#")]
    text = "\n".join(body).strip()
    if max_chars:
        text = text[:max_chars]
    return text

def run(prompt, max_tokens=128, label=""):
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.loads(r.read().decode())
    dt = time.time() - t0
    u = out.get("usage", {})
    pt = u.get("prompt_tokens")
    ct = u.get("completion_tokens")
    print(f"[{label}] chars={len(prompt)} prompt_tokens={pt} completion_tokens={ct} wall={dt:.1f}s")
    if pt and ct:
        print(f"[{label}] rough_generation_tps={ct/dt:.2f} (includes prefill)")
    txt = out["choices"][0]["message"]["content"]
    print(f"[{label}] text={txt[:160]!r}")
    return dt

if __name__ == "__main__":
    src = sys.argv[1]
    mt = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    label = sys.argv[3] if len(sys.argv) > 3 else "bench"
    lim = int(sys.argv[4]) if len(sys.argv) > 4 else None
    if os.path.isfile(src):
        p = load_prompt(src, lim)
    else:
        p = src
    run(p, mt, label)
