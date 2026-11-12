"""Run selected vision probes with extra environment overrides."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, "build", "infer_serve_nordc.exe")
MODEL = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
PORT = 8099


def wait_health(timeout=300.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return True
        except Exception:
            time.sleep(2.0)
    return False


def main():
    env_extra = {}
    cases = []
    for arg in sys.argv[1:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            env_extra[k] = v
        else:
            cases.append(arg)
    env = dict(os.environ)
    env["PATH"] = env["PATH"] + r";C:\Program Files\AMD\ROCm\7.2\bin"
    env.update(env_extra)
    print("env:", env_extra, flush=True)
    for name in cases:
        proc = subprocess.Popen(
            [EXE, MODEL, "--ctx", "8192", "--kv", "rk4v4-e8", "--port", str(PORT), "--vision", "1"],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(ROOT, "build", "_vprobe.err"), "ab"),
        )
        try:
            if not wait_health():
                print("%-10s SERVER TIMEOUT" % name, flush=True)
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
            with urllib.request.urlopen(req, timeout=600) as r:
                answer = json.loads(r.read().decode())["choices"][0]["message"]["content"]
            print("%-10s -> %s" % (name, answer.replace("\n", " | ")), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            time.sleep(1.0)


if __name__ == "__main__":
    main()
