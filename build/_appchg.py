import io
p=r"D:/ninfer-hip-migrate/releases/ninfer-hip-0.1.0-pre-r6/docs/CHANGELOG.md"
body = """

## 追加（2026-11-02）：GDN 的 IQ4 查表改共享内存（+2.2~3.0% AR）

- **机制**：GDN 投影（qkv 10240 行 + z 6144 行、k=5120、IQ4_XS）走 `ggml_bridge_vec.cuh` 的向量内核，其 4-bit 解码 `iq4_decode_sequential` 原先逐 nibble 索引发 `__constant__ kvalues_iq4nl`；每 lane 索引不同 ⇒ 常量缓存串行 replay（每块 32 次查找）。
- **改法**：把那 16 字节打包成 4 个 u32（`0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535`）并复用内核已有的 `__shared__ table[]`（`kTableWords` 0→4），解码改从 smem 索引。`Decoder<IQ4_XS>` 与 `Decoder<IQ4_NL>` 同时受益。
- **实测**（int4 rk4v4-e8，graph on）：AR tasks_t3kL 35.66-35.93 → **36.73**；AR tasks_long(32K) 31.01-31.28 → **31.81**；MTP dw2 75.21 → 74.81（中性）。三臂 IDS 与基线逐 token 相同 ⇒ 数值正确。GDN 有效带宽 373 → ~420 GB/s。
- 重建：`set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF&& build\\_rebuild_g.bat ops\\linear\\gguf\\ggml_vec_iq4_xs.cu`。exe = 193,916,416 B。

## 追加（2026-11-02）：MTP 接受率实测 —— 不是瓶颈（推翻旧结论）

引擎自带计数器（`program/speculative/mtp.cpp:387` 的 `[mtp-timing] accepted/round`，需 `NINFER_PROFILE_DECODE=1` + `--no-graph`），真实 12K 文本（tasks_12k，prompt=17507）：

| 档位 | accepted/round | 折算 |
|---|---|---|
| dw1 | 0.75 / 0.81 / 0.94 | p1 ≈ 75-94% |
| dw2 | 1.31 / 1.44（满分 2） | p1 ≈ 83%，p2 ≈ 73% |
| 计数语料 tasks_t3kL | 2.00 / 1.94 | ≈97%（语料易预测） |

- `--kv bf16` 与 `--kv rk4v4-e8` 的 accepted/round **完全相同**（2.00 / 1.94）⇒ 草稿读量化 KV 不是问题。
- 结论：MTP 头与链路正常，接受率已达参考水平；发布文档里 74.8-77.8 t/s 的 MTP 数字来自**计数语料（接受率 ~97%）**，属于最好情况；真实文本 dw2 约 52-56 t/s（1.5-1.6×）。
- 真正瓶颈是 verify 轮成本：T=3 的 run_layers ≈ 47.5 ms vs AR(T=1) 29.2 ms。

## 追加（2026-11-02）：mmq 张量核路线对 T>1 投影无效（否定结论）

- 现成开关 `NINFER_MMQ_IQ3S=1` / `NINFER_MMQ_Q6K=1`（`ops/linear/gguf/ggml_bridge.cu:332-355 has_matrix_kernel()`），确实会把 IQ3_S 从 vec 内核切到整数张量核矩阵内核（`gguf_linear.cpp:291` 分支）。
- A/B（tasks_t3kL ctx8192 max-new64 dw2）：base **75.21** / IQ3S-mmq **75.05** / 两开 **74.96**；prefill 840 → 823/826。
- ⇒ T>1 的投影是**反量化 ALU 受限**，不是点积受限；换成 mma 只是把点积替换掉，反量化工作量不变。想继续压 verify 轮成本必须做「一次反量化 + 跨列复用 + 更多 warp」的专用内核（结构性工作，未做）。
"""
with io.open(p,"a",encoding="utf-8") as f:
    f.write(body)
print("appended", len(body))
