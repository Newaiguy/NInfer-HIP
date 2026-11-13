"""KV recall matrix: needle depth x resident window, default knobs only.

Every case must reproduce the reference tokens. Also records the recalled page run so a
width change is visible in the log, not only in the answer.
"""
import os
import subprocess
import sys

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, r"build\infer_mini.exe")
MODEL = r"E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
CAP = os.path.join(ROOT, r"probe_rebuilt\run_capture.py")
GT = "45 669 24312 10846 8006 5434 12 19 19 22 16 248046"
CASES = [
    ("tasks_needle_q25.txt", "32768"),
    ("tasks_needle_q50.txt", "32768"),
    ("tasks_needle_q75.txt", "32768"),
    ("tasks_needle_q92.txt", "32768"),
    ("tasks_needle_mid_q.txt", "20480"),
]


def run(task: str, resident: str) -> bool:
    env = dict(os.environ)
    env.update({
        "NINFER_SINK_TOKENS": "2048",
        "NINFER_RESIDENT_TOKENS": resident,
        "NINFER_KV_ARCHIVE": "1",
        "NINFER_KV_ARCHIVE_MIB": "4096",
        "NINFER_KV_RETRIEVE": "1",
        "NINFER_KV_RETRIEVE_TRACE": "1",
    })
    cmd = [sys.executable, CAP, EXE, MODEL, "--tasks", os.path.join(ROOT, task),
           "--ctx", "262144", "--max-new", "16", "--kv", "rk4v4-e8"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                          timeout=2400, env=env)
    text = (proc.stdout or "") + (proc.stderr or "")
    tag = f"{os.path.splitext(task)[0]}_{resident}"
    with open(os.path.join(ROOT, rf"build\_kvmatrix_{tag}.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    ids = next((line for line in text.splitlines() if line.startswith("===IDS")), "")
    pages = next((line for line in text.splitlines() if line.startswith("[kv-recall] attempt")), "")
    sel = next((line for line in text.splitlines() if "[kv-rank] selected" in line), "")
    got = ids.split("=", 1)[-1].strip() if "=" in ids else ""
    ok = got == GT
    print(f"{task:28s} resident={resident:6s} {'GT-MATCH' if ok else 'MISMATCH'}", flush=True)
    print("   " + (ids or "(no ids)"), flush=True)
    print("   " + pages, flush=True)
    print("   " + sel, flush=True)
    return ok


results = [run(task, res) for task, res in CASES]
print(f"\n{sum(results)}/{len(results)} cases reproduce the reference tokens", flush=True)
sys.exit(0 if all(results) else 1)
