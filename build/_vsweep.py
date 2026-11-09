import json, os, subprocess, sys, time, urllib.request

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, "build", "infer_serve_nordc.exe")
MODEL = "E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
PORT = 8099
CASES = [
    ("_req_corner.json", "top-left"),
    ("_req_corner_tr.json", "top-right"),
    ("_req_bars.json", "red blue green"),
    ("_req_corner_bl.json", "bottom-left"),
    ("_req_ud_top.json", "top"),
    ("_req_ud_bot.json", "bottom"),
    ("_req_txt.json", "NINFER"),
]


def health(timeout=180.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as response:
                if b"ok" in response.read():
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def ask(body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001
        return f"<error {error}>"
    choices = payload.get("choices") or [{}]
    return (choices[0].get("message") or {}).get("content", "").strip().replace("\n", " ")[:90]


def run(scale):
    env = dict(os.environ)
    env["PATH"] = env["PATH"] + r";C:\Program Files\AMD\ROCm\7.2\bin"
    if scale is None:
        env.pop("NINFER_VISION_SCALE", None)
    else:
        env["NINFER_VISION_SCALE"] = scale
    log = open(os.path.join(ROOT, "build", f"_vs_{scale or 'default'}.err"), "wb")
    process = subprocess.Popen(
        [EXE, MODEL, "--ctx", "8192", "--kv", "rk4v4-e8", "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=log,
        env=env,
    )
    try:
        if not health():
            return f"scale={scale}: server did not come up"
        rows = []
        for name, expected in CASES:
            body = open(os.path.join(ROOT, "build", name), encoding="utf-8").read()
            rows.append(f"{name[5:-5]}: {ask(body)}")
        return f"scale={scale}: " + " | ".join(rows)
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except Exception:  # noqa: BLE001
            process.kill()
        log.close()
        time.sleep(3.0)


def main():
    scales = sys.argv[1:] or ["0.002", "0.004", "0.01", "0.02"]
    for scale in scales:
        print(run(scale), flush=True)


if __name__ == "__main__":
    main()
