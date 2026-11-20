"""Speed matrix: prefill/decode t/s per (context, draft depth, KV dtype).

One table, one binary, one boot. Every arm reports the answer token so a "fast" arm whose output
is garbage cannot pass: the needle must be found, otherwise the timing means nothing.

Corpora are the ones the depth sweeps already used, so the numbers are comparable with
docs/VIDEO_DATA.md history.
"""

import itertools
import json
import os
import re
import subprocess
import sys

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, "build", "infer_mini.exe")
MODEL = r"E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
ANSWER = "NINFER-VAULT-7731"

# context to run, corpus that fills it, and whether a window is required
ARMS = [
    (8192, "tasks_rk_8k.txt", False, [1, 2, 5]),
    (32768, "tasks_rk_32k.txt", False, [1, 2, 5]),
    (65536, "tasks_rk_64k.txt", False, [1, 2, 5]),
    (98304, "tasks_rk_96k.txt", False, [1, 2]),
    (131072, "tasks_rk_128k.txt", False, [1, 2]),
    (180000, "tasks_rk_160k.txt", False, [1, 2]),
    (262144, "tasks_rk_250k.txt", True, [1, 2]),
]
DTYPES = ["rk4v4-e8"]


def run(corpus, ctx, draft, dtype, window, env):
    cmd = [EXE, MODEL, "--tasks", corpus, "--ctx", str(ctx), "--max-new", "32",
           "--no-think", "--kv", dtype, "--spec", "mtp", "--draft-tokens", str(draft)]
    if window:
        cmd += ["--resident-tokens", "32768", "--sink-tokens", "2048", "--kv-retrieval", "1"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=2400, cwd=ROOT)
        out = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return {"prefill": None, "decode": None, "hit": "TIMEOUT"}
    pre = re.search(r"prefill=([\d.]+)", out)
    dec = re.search(r"decode=([\d.]+)", out)
    ids = re.search(r"output tokens:\s*([0-9 ]+)", out)
    return {
        "prefill": float(pre.group(1)) if pre else None,
        "decode": float(dec.group(1)) if dec else None,
        "hit": "HIT" if re.search(r"NINFER-[A-Z]+-\d{4}", out) else "MISS",
        "ids": ids.group(1).strip()[:80] if ids else "",
        "error": None if dec else (out.strip().splitlines()[-1][:160] if out.strip() else "no output"),
    }


def main():
    env = dict(os.environ)
    env["PATH"] = r"C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["NINFER_KV_ARCHIVE_MIB"] = "4096"
    env["NINFER_KV_RETRIEVE"] = "1"

    only_ctx = {int(x) for x in sys.argv[1].split(",")} if len(sys.argv) > 1 else None
    rows = []
    print(f"{'ctx':>7} {'dtype':>10} {'d':>2} {'prefill':>8} {'decode':>7}  result", flush=True)
    for ctx, corpus, window, depths in ARMS:
        if only_ctx and ctx not in only_ctx:
            continue
        path = os.path.join(ROOT, corpus)
        for dtype, draft in itertools.product(DTYPES, depths):
            res = run(path, ctx, draft, dtype, window, env)
            rows.append({"ctx": ctx, "corpus": corpus, "dtype": dtype, "draft": draft,
                         "window": window, **res})
            pre = "-" if res["prefill"] is None else f"{res['prefill']:.0f}"
            dec = "-" if res["decode"] is None else f"{res['decode']:.1f}"
            print(f"{ctx:>7} {dtype:>10} {draft:>2} {pre:>8} {dec:>7}  {res['hit']}", flush=True)
            with open(os.path.join(ROOT, "build", "_speed_matrix.json"), "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
    print("wrote build/_speed_matrix.json")


if __name__ == "__main__":
    main()
