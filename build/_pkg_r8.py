import hashlib
import os
import shutil

ROOT = r"D:\ninfer-hip-migrate"
BASE = os.path.join(ROOT, "releases", "ninfer-hip-0.1.0-pre-r7")
REL = os.path.join(ROOT, "releases", "ninfer-hip-0.1.0-pre-r8")

if os.path.exists(REL):
    shutil.rmtree(REL)
shutil.copytree(BASE, REL, symlinks=False,
               ignore=shutil.ignore_patterns("MANIFEST.sha256"))

overlay = [
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\storage\kv_retrieval.h"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\storage\kv_retrieval.h")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\storage\kv_retrieval.cu"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\storage\kv_retrieval.cu")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\storage\kv_archive.h"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\storage\kv_archive.h")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\storage\kv_archive.cpp"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\storage\kv_archive.cpp")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\storage\context.cpp"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\storage\context.cpp")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\execution\text.cpp"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\execution\text.cpp")),
    (os.path.join(ROOT, "ninfer", "src", r"models\qwen3_5\program\prefill.cpp"),
     os.path.join("src", "infer", "src", r"models\qwen3_5\program\prefill.cpp")),
    (os.path.join(ROOT, "milestones", "20260928_decode26_prefill431", "probe", "mini_main.cpp"),
     os.path.join("harness", "mini_main.cpp")),
    (os.path.join(ROOT, "build", "infer_mini_nordc.exe"),
     os.path.join("bin", "ninfer_mini_nordc.exe")),
]
done = []
for source, relative in overlay:
    target = os.path.join(REL, relative)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target)
    done.append(relative)

lines = []
for base, _dirs, files in os.walk(REL):
    for name in sorted(files):
        if name == "MANIFEST.sha256":
            continue
        path = os.path.join(base, name)
        relative = os.path.relpath(path, REL).replace("\\", "/")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        lines.append(f"{digest}  {relative}")
lines.sort(key=lambda row: row.split("  ", 1)[1])
with open(os.path.join(REL, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as handle:
    handle.write("\n".join(lines) + "\n")

print("release:", REL)
print("overlaid:", len(done))
for row in done:
    print("  +", row)
print("total files:", len(lines))
print("exe bytes:", os.path.getsize(os.path.join(REL, "bin", "ninfer_mini_nordc.exe")))
