"""Turn build/_speed_matrix.json into docs/SPEED.md and a depth recommendation.

Rules:
  * an arm only counts if the needle was actually returned (a fast wrong answer is not a result);
  * the recommendation is the fastest correct depth per context band, and then - since one depth
    has to serve every request - the band edge where depth 5 stops winning.
"""

import io
import json
import os
import re
from collections import defaultdict

ROOT = r"D:\ninfer-hip-migrate"
SRC = os.path.join(ROOT, "build", "_speed_matrix.json")
OUT = os.path.join(ROOT, "docs", "SPEED.md")


def main():
    with io.open(SRC, encoding="utf-8") as f:
        rows = json.load(f)
    ok = [r for r in rows if r["hit"] == "HIT" and r["decode"]]
    bad = [r for r in rows if r not in ok]

    by_ctx = defaultdict(list)
    for r in ok:
        by_ctx[r["ctx"]].append(r)

    lines = ["# 速度矩阵（int4 KV，针必须命中）\n",
             "由 `build/_speed_doc.py` 从 `build/_speed_matrix.json` 生成，**不要手改**。\n",
             "| ctx | 窗口 | 深度 | prefill t/s | decode t/s | 针 |",
             "|---|---|---|---|---|---|"]
    for ctx in sorted(by_ctx):
        for r in sorted(by_ctx[ctx], key=lambda x: x["draft"]):
            lines.append(f"| {ctx:,} | {'是' if r['window'] else '否'} | {r['draft']} | "
                         f"{r['prefill']:.0f} | {r['decode']:.1f} | {r['hit']} |")
    lines.append("")

    lines.append("## 每档最优深度\n")
    best = {}
    for ctx in sorted(by_ctx):
        cand = max(by_ctx[ctx], key=lambda r: r["decode"])
        best[ctx] = cand["draft"]
        lines.append(f"- {ctx:,} token：深度 {cand['draft']}，{cand['decode']:.1f} t/s")
    lines.append("")

    # Where does depth 5 stop winning? That is the only boundary the shipped rule needs.
    band5 = [c for c, d in best.items() if d == 5]
    lines.append("## 结论\n")
    if band5:
        lines.append(f"- 深度 5 在 {min(band5):,}–{max(band5):,} token 区间最优。")
    others = {c: d for c, d in best.items() if d != 5}
    if others:
        lo = min(others)
        lines.append(f"- 从 {lo:,} token 起最优点变成深度 {others[lo]}。")

    # A sudden drop between neighbouring no-window contexts means the attention scan took over the
    # step; that is the point where the window stops being optional.
    nowin = [c for c in sorted(by_ctx) if not by_ctx[c][0]["window"]]
    for prev, cur in zip(nowin, nowin[1:]):
        a = max(r["decode"] for r in by_ctx[prev])
        b = max(r["decode"] for r in by_ctx[cur])
        if b < 0.6 * a:
            win = [c for c in by_ctx if by_ctx[c][0]["window"]]
            bonus = ""
            if win:
                best_win = max(max(r["decode"] for r in by_ctx[c]) for c in win)
                bonus = f"；而 {max(win):,} token 开窗口仍有 {best_win:.1f} t/s"
            lines.append(f"- **{cur:,} token 无窗口掉到 {b:.1f} t/s**（{prev:,} 时是 {a:.1f}）"
                         f"：从这一档起必须开窗口{bonus}。")
    if bad:
        seen_ctx = {}
        for r in bad:
            err = (r.get("error") or "没有命中针")
            if "runtime reservation requires" in err:
                err = "常驻容量不够（mini 总是加载视觉；serve 用 --no-vision 才能到 181K）"
            seen_ctx.setdefault(r["ctx"], err[:80])
        for ctx in sorted(seen_ctx):
            lines.append(f"- {ctx:,} 未计入：" + seen_ctx[ctx])
    lines.append("")

    body = "\n".join(lines) + "\n"
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(body)
    print("wrote", OUT, len(body), "chars")
    print(json.dumps({str(k): v for k, v in best.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
