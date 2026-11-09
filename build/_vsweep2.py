import json, os, subprocess, sys, time, urllib.request

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, "build", "infer_serve_nordc.exe")
MODEL = "E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
PORT = 8099
CASES = [
    ("_req_quad4.json", "quad4"),
    ("_req_corner.json", "TL"),
    ("_req_corner_tr.json", "TR"),
    ("_req_corner_bl.json", "BL"),
    ("_req_bars.json", "bars"),
    ("_req_txt.json", "txt"),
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
        with urllib.request.urlopen(request, timeout=900) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001
        return f"<error {error}>"
    choices = payload.get("choices") or [{}]
    content = (choices[0].get("message") or {}).get("content", "")
    return " ".join(content.split())[:110]


def with_server(env_extra, body):
    env = dict(os.environ)
    env["PATH"] = env["PATH"] + r";C:\Program Files\AMD\ROCm\7.2\bin"
    for name in ("NINFER_VISION_SCALE", "NINFER_VISION_HW_SWAP"):
        env.pop(name, None)
    env.update(env_extra)
    log = open(os.path.join(ROOT, "build", "_vs_run.err"), "wb")
    process = subprocess.Popen(
        [EXE, MODEL, "--ctx", "8192", "--kv", "rk4v4-e8", "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=log,
        env=env,
    )
    try:
        if not health():
            return "<no server>"
        return ask(body)
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except Exception:  # noqa: BLE001
            process.kill()
        log.close()
        time.sleep(3.0)


def run(scale):
    env_extra = {}
    if scale not in (None, "default"):
        env_extra["NINFER_VISION_SCALE"] = scale
    rows = []
    for name, tag in CASES:
        body = open(os.path.join(ROOT, "build", name), encoding="utf-8").read()
        rows.append(f"{tag}={with_server(env_extra, body)}")
    print(f"scale={scale or 'default'} :: " + " | ".join(rows), flush=True)


def main():
    for scale in (sys.argv[1:] or ["default"]):
        run(scale)


if __name__ == "__main__":
    main()
