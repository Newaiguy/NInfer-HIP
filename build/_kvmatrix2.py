"""KV recall matrix v2: recall must reproduce the full-context answer, per needle depth.

Each corpus hides a different passphrase, so there is no single reference string. The oracle is
the same prompt run with a window wide enough to hold it: no sliding, no archive, no recall.
A recall run at a narrow resident window must return exactly those tokens.
"""
import os
import re
import subprocess
import sys

ROOT = r"D:\ninfer-hip-migrate"
EXE = os.path.join(ROOT, r"build\infer_mini.exe")
MODEL = r"E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
CAP = os.path.join(ROOT, r"probe_rebuilt\run_capture.py")

CASES = [
    ("tasks_needle_q25.txt", "q25"),
    ("tasks_needle_q50.txt", "q50"),
    ("tasks_needle_q75.txt", "q75"),
    ("tasks_needle_q92.txt", "q92"),
    ("tasks_needle_mid_q.txt", "mid"),
]


def capture(task: str, tag: str, env_extra: dict, ctx: str) -> str:
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [sys.executable, CAP, EXE, MODEL, "--tasks", os.path.join(ROOT, task),
           "--ctx", ctx, "--max-new", "16", "--kv", "rk4v4-e8"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                          timeout=2400, env=env)
    text = (proc.stdout or "") + (proc.stderr or "")
    with open(os.path.join(ROOT, rf"build\_kvm2_{tag}.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    match = re.search(r"===IDS [^=]+===\s*([0-9 ]+)", text)
    return match.group(1).strip() if match else ""


REF_ENV = {}                                    # wide window: no sliding at all
REF_CTX = "110000"
RECALL_ENV = {
    "NINFER_SINK_TOKENS": "2048",
    "NINFER_RESIDENT_TOKENS": "32768",
    "NINFER_KV_ARCHIVE": "1",
    "NINFER_KV_ARCHIVE_MIB": "4096",
    "NINFER_KV_RETRIEVE": "1",
}

rows = []
for task, tag in CASES:
    ref = ""
    if tag != "mid":                            # mid has a known GT and no wide-window fit
        ref = capture(task, f"{tag}_ref", REF_ENV, REF_CTX)
    got = capture(task, f"{tag}_recall", RECALL_ENV, "262144")
    ok = bool(got) and got == ref
    rows.append((tag, ok, ref, got))
    print(f"{tag:4s} {'MATCH' if ok else ('NO-REF' if not ref else 'DIFF')}", flush=True)
    print(f"   ref: {ref or '(none)'}", flush=True)
    print(f"   got: {got or '(none)'}", flush=True)

print()
print(f"{sum(1 for _, ok, _, _ in rows if ok)}/{len(rows)} depths reproduce their full-context answer")
