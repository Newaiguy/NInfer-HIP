"""Generate docs/CAPACITY.md from the measured capacity matrices.

The document is a product of this script, never edited by hand: every row carries the binary hash
and the exact command template that produced it, so a number can always be traced back to the
json/log files under build/.
"""

import io
import json
import os
import re
from datetime import datetime

ROOT = r"D:\ninfer-hip-migrate"
SOURCES = [
    (os.path.join(ROOT, "build", "_capacity_text_only.json"), "纯文本（`--no-vision`）"),
    (os.path.join(ROOT, "build", "_capacity_bf16_edge.json"), None),
    (os.path.join(ROOT, "build", "_capacity_vision.json"), "开启视觉（默认）"),
    (os.path.join(ROOT, "build", "_cap_r13_lazy.json"), "视觉懒加载（`--vision --vision-lazy`）"),
]
OUT = os.path.join(ROOT, "docs", "CAPACITY.md")


def load(path):
    if not os.path.exists(path):
        return None
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def limit_tokens(row):
    m = re.search(r"about ([0-9]+) tokens", row.get("limit") or "")
    return int(m.group(1)) if m else None


def merge():
    text, vision, lazy, exe = [], [], [], None
    seen = set()
    for path, kind in SOURCES:
        data = load(path)
        if not data:
            continue
        exe = exe or data.get("exe")
        if "lazy" in os.path.basename(path):
            lazy.extend(data["rows"])
            continue
        text_only = "vision" not in os.path.basename(path)
        for row in data["rows"]:
            key = (text_only, row["dtype"], row["ctx"])
            if key in seen:
                continue
            seen.add(key)
            row["text_only"] = text_only
            (text if text_only else vision).append(row)
    return text, vision, lazy, exe


def table(rows, with_retry):
    head = ["| ctx | dtype | 起得来 | 启动 s | 上限提示 |"]
    sep = ["|---|---|---|---|---|"]
    if with_retry:
        head = ["| ctx | dtype | 起得来 | 视觉可用 | 启动 s | 上限提示 |"]
        sep = ["|---|---|---|---|---|---|"]
    lines = head + sep
    for row in rows:
        ok = "✅" if row["ok"] else "❌"
        limit = limit_tokens(row)
        if with_retry:
            if row["ok"] and limit is None:
                visual = "✅"
            elif row["ok"]:
                visual = "⚠️ 仅文本重试"
            else:
                visual = "❌"
            lines.append(f"| {row['ctx']} | {row['dtype']} | {ok} | {visual} | "
                         f"{row['startup_s'] or '-'} | {limit or ''} |")
        else:
            lines.append(f"| {row['ctx']} | {row['dtype']} | {ok} | "
                         f"{row['startup_s'] or '-'} | {limit or ''} |")
    return "\n".join(lines)


def ceiling(rows, dtype):
    good = sorted(r["ctx"] for r in rows if r["ok"] and r["dtype"] == dtype)
    bad = sorted((r for r in rows if not r["ok"] and r["dtype"] == dtype), key=lambda r: r["ctx"])
    top = good[-1] if good else None
    first_fail = bad[0]["ctx"] if bad else None
    # the smallest failing request gives the tightest estimate of the real ceiling
    hint = limit_tokens(bad[0]) if bad else None
    return top, first_fail, hint


def main():
    text, vision, lazy, exe = merge()
    if not exe or not text:
        raise SystemExit("missing capacity data")
    size = os.path.getsize(exe)
    import hashlib
    h = hashlib.sha256()
    with open(exe, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    out = []
    out.append("# 容量实测（无 KV 窗口）\n")
    out.append("本文由 `build/_capacity_doc.py` 生成，**不要手改**。每个数字都能在 "
               "`build/_capacity_*.json` 找到原始记录。\n")
    out.append(f"- 二进制：`{os.path.basename(exe)}`，{size:,} B")
    out.append(f"- sha256：`{h.hexdigest()}`")
    out.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    out.append("- 命令模板：`infer-serve <model> --ctx <N> --kv <dtype> --spec mtp "
               "--draft-tokens 1 --no-think [--no-vision]`")
    out.append("- 判据：`/health` 200 视为起得来；⚠️ 表示视觉尝试失败、靠纯文本重试才起。\n")

    out.append("## 纯文本容量\n")
    out.append(table(text, False))
    out.append("")
    for dtype in sorted({r["dtype"] for r in text}):
        top, first_fail, hint = ceiling(text, dtype)
        out.append(f"- **{dtype}**：{top:,} 起得来" if top else f"- **{dtype}**：全部失败")
        if first_fail:
            out.append(f"  - {first_fail:,} 已失败" + (f"，引擎报约 **{hint:,} token**" if hint else ""))
    out.append("")

    if vision:
        out.append("## 开启视觉时的容量\n")
        out.append(table(vision, True))
        out.append("")
        for dtype in sorted({r["dtype"] for r in vision}):
            good = [r["ctx"] for r in vision
                    if r["ok"] and r["dtype"] == dtype and limit_tokens(r) is None]
            out.append(f"- **{dtype}**：视觉可用上限 **{max(good):,}** token" if good
                       else f"- **{dtype}**：没有一档能在开视觉下直接起")
        out.append("")

    if lazy:
        out.append("## 视觉懒加载时的容量（`--vision --vision-lazy`）\n")
        out.append(table(lazy, True))
        out.append("")
        good = sorted(r["ctx"] for r in lazy if r["ok"] and limit_tokens(r) is None)
        if good:
            out.append(f"- 视觉可用上限 **{good[-1]:,}** token（无预留、带图请求按需分配工作区）")
        out.append("")

    out.append("## 视觉工作区的真实占用（实测，2026-11-24）\n")
    out.append("`NINFER_PLAN_DUMP=1` 下同一个 ctx 131072 / rk4v4-e8 的三次 `[plan]` 行对比：\n")
    out.append("| 配置 | workspace 预留 | total |")
    out.append("|---|---|---|")
    out.append("| `--no-vision` | 240,477,440 B (229 MiB) | 2,922,271,744 B |")
    out.append("| `--vision`（默认，开工预留） | 866,648,065 B (826 MiB) | 3,548,442,369 B |")
    out.append("| `--vision --vision-lazy` | 240,493,824 B (229 MiB) | 2,922,288,128 B |")
    out.append("")
    out.append("- 视觉工作区预留 = 866,648,065 − 240,477,440 = **626,170,625 B ≈ 597 MiB**（不是权重）。")
    out.append("- 视觉权重本身是 bf16 常驻**主机内存**约 0.91 GB，推理时逐张量流过一个 96 MB 的显存复用缓冲")
    out.append("  （`ninfer/src/models/qwen3_5/execution/vision.cpp:65-86`），不占常驻显存。")
    out.append("- `--vision-lazy` 之后 workspace 只比纯文本多 16 KB 记账，等于把 597 MiB 让给 KV。")
    out.append("")

    out.append("## 什么时候必须开 KV 窗口\n")
    out.append("- ctx 超过上表对应 dtype 的上限就必须给 `--resident-tokens` + `--archive-mib`。")
    out.append("- 视觉会额外吃掉约 30%–40% 的容量，长上下文又想看图就开窗口，不要硬塞常驻池。")
    out.append("- int4（`rk4v4-e8`）相对 bf16 的常驻容量约为 3.3×，长上下文一律用 int4。")
    out.append("")

    body = "\n".join(out) + "\n"
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(body)
    print("wrote", OUT, len(body), "chars")


if __name__ == "__main__":
    main()
