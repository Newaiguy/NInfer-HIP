"""Run the nine-image vision regression against the shipped r4 serve binary."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.environ.get("SERVE_EXE", os.path.join(ROOT, "build", "infer_serve_r6.exe"))
MODEL = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
TEMPLATE = os.path.join(ROOT, "_prod_013r2", "chat_template_medium.jinja")
PORT = 8099


def wait_ready(timeout=420.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=5) as r:
                    body = r.read().decode()
                    if path == "/health" and '"ok"' in body:
                        return True
                    if path == "/v1/models" and '"data"' in body:
                        return True
            except Exception:
                pass
        time.sleep(2.0)
    return False


def main():
    cases = [a for a in sys.argv[1:]]
    env = dict(os.environ)
    env["PATH"] = env["PATH"] + r";C:\Program Files\AMD\ROCm\7.2\bin"
    results = {}
    for name in cases:
        cmd = [EXE, MODEL, "--host", "127.0.0.1", "--port", str(PORT),
               "--model-name", "ninfer-qwen3", "--ctx", "8192",
               "--kv", "rk4v4-e8", "--no-think"]
        if os.path.exists(TEMPLATE):
            cmd += ["--chat-template", TEMPLATE]
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                stderr=open(os.path.join(ROOT, "build", "_vprobe_r4.err"), "ab"))
        try:
            if not wait_ready():
                print("%-10s SERVER TIMEOUT" % name, flush=True)
                results[name] = "TIMEOUT"
                continue
            payload = json.load(open(os.path.join(ROOT, "build", "_req_%s.json" % name), encoding="utf-8"))
            payload["max_tokens"] = 60
            payload["temperature"] = 0.0
            payload["seed"] = 42
            payload.pop("stream", None)
            req = urllib.request.Request(
                "http://127.0.0.1:%d/v1/chat/completions" % PORT,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=900) as r:
                body = json.loads(r.read().decode())
            answer = body["choices"][0]["message"].get("content") or ""
            print("%-10s -> %s" % (name, answer.replace("\n", " | ")), flush=True)
            results[name] = answer
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            time.sleep(1.5)
    out = os.path.join(ROOT, "build", "_vprobe_r4_results.json")
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
