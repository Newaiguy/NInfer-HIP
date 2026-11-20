"""Capacity matrix: what context fits without a KV window, per KV storage type.

Each row answers one question with evidence: launch the server with NINFER_PLAN_DUMP=1, wait for
/health, and keep the log. Numbers in docs/CAPACITY.md must come from this script, never from a
hand-written note.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\ninfer-hip-migrate"
MODEL = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
PORT = 8121

DEFAULT_EXE = os.path.join(ROOT, "build", "infer_serve_r5.exe")
CTX_LIST = [65536, 98304, 131072, 163840, 180000, 196608, 229376, 262144]
DTYPES = os.environ.get("CAP_DTYPES", "rk4v4-e8,bf16").split(",")
EXTRA = os.environ.get("CAP_EXTRA", "").split()

PLAN = re.compile(r"\[plan\][^\n]*")
CAPACITY = re.compile(r"largest capacity[^\n]*|about ([0-9]{3,7}) tokens")
ERROR = re.compile(r"(fatal|FATAL|error:|failed)[^\n]*")


def probe(exe, dtype, ctx, draft, results_dir):
    tag = f"{dtype}_{ctx}_d{draft}"
    log_path = os.path.join(results_dir, f"cap_{tag}.log")
    cmd = [
        exe,
        MODEL,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--model-name", "ninfer-qwen3",
        "--ctx", str(ctx),
        "--kv", dtype,
        "--spec", "mtp",
        "--draft-tokens", str(draft),
        "--no-think",
    ] + EXTRA
    env = dict(os.environ)
    env["NINFER_PLAN_DUMP"] = "1"
    env["NINFER_ITER_TRACE"] = "0"
    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ok = False
        deadline = started + 120.0
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1.0) as r:
                    if r.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(0.5)
        elapsed = time.time() - started
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
    text = open(log_path, encoding="utf-8", errors="replace").read()
    plan = PLAN.search(text)
    cap = CAPACITY.search(text)
    err = ERROR.search(text)
    row = {
        "dtype": dtype,
        "ctx": ctx,
        "draft": draft,
        "ok": ok,
        "startup_s": round(elapsed, 1) if ok else None,
        "plan": plan.group(0).strip() if plan else None,
        "limit": cap.group(0).strip() if cap else None,
        "error": (err.group(0).strip()[:200] if err else None),
        "log": log_path,
    }
    print(json.dumps({k: row[k] for k in ("dtype", "ctx", "ok", "startup_s", "limit")},
                     ensure_ascii=False), flush=True)
    return row


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_EXE
    draft = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    ctxs = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else CTX_LIST
    results_dir = os.path.join(ROOT, "build", "_capacity_logs")
    os.makedirs(results_dir, exist_ok=True)
    rows = []
    for dtype in DTYPES:
        for ctx in ctxs:
            rows.append(probe(exe, dtype, ctx, draft, results_dir))
    out = os.environ.get("CAP_OUT", os.path.join(ROOT, "build", "_capacity_matrix.json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"exe": exe, "draft": draft, "rows": rows}, f, indent=2, ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
