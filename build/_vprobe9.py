"""Run the nine vision probes, one server process per image."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, "build", "infer_serve_nordc.exe")
MODEL = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
CASES = ["quad4", "big_tl", "big_tr", "big_bl", "corner", "corner_tr", "bars", "red", "blue"]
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


def run_case(name):
    payload = json.load(open(os.path.join(ROOT, "build", "_req_%s.json" % name), encoding="utf-8"))
    payload["max_tokens"] = 80
    payload.pop("stream", None)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % PORT,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]


def main():
    env = dict(os.environ)
    env["PATH"] = env["PATH"] + r";C:\Program Files\AMD\ROCm\7.2\bin"
    for name in CASES:
        proc = subprocess.Popen(
            [EXE, MODEL, "--ctx", "8192", "--kv", "rk4v4-e8", "--port", str(PORT), "--vision", "1"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not wait_health():
                print("%-10s SERVER TIMEOUT" % name, flush=True)
                continue
            answer = run_case(name).replace("\n", " | ")
            print("%-10s -> %s" % (name, answer[:120]), flush=True)
        except Exception as exc:  # noqa: BLE001
            print("%-10s ERR %s" % (name, exc), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                proc.kill()
            time.sleep(1.0)


if __name__ == "__main__":
    main()
