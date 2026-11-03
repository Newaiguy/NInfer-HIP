# 2026-11-03 定位结果：old6 的 10% 藏在哪些 obj 里

## 方法（可复核）
- 用 llvm-ar 把 build_nordc/ninfer_hip.lib.goldbak（11-03 10:07，313,864,184 B，422 obj）全部抽出到 build/_gz。
- 读每个 obj 的 COFF 头 TimeDateStamp（偏移 4..8）得到编译时间；掩掉该字段后与今天全量重建的 obj 比 sha256。
  结果：**376/422 逐字节相同**，46 个不同；编译器与编译参数完全可复现（不是 codegen 漂移）。
- 编译代分布：10-26 14:20 = 348 个；10-13/09-27 等第三方 = 12 个；10-27~10-31 增量 = 14 个；11-01 = 1 个（decode_t1_wmma_launch.cu）；**11-03 00:43-01:12 = 34 个**。
- old6（11-01 17:46 链接）与 goldbak 的差异 = 精确等于那 34 个 obj。

## 单变量替换实验结果（全部同一命令、串行、交替验证过无时钟漂移）
| 编号 | 库构成 | 8K cp8km | 96K fw96k | MTP dw2 |
|---|---|---|---|---|
| old6 | 11-01 链接（不可复现） | **35.72** | **25.41** | **78.50** |
| A | goldbak（11-03 10:07 库） | 32.20 | 21.82 | 71.13 |
| H2 | A + 回退 ksplit 暂存行（重编 11 TU） | 32.24 | 21.83 | 70.29 |
| H3 | 全量新库 + 旧 decode_t1 obj | 29.36 | 20.35 | - |
| H4 | A + 今天重编的 15 个 ggml vec obj（含 IQ4 查表改动） | **29.01** | 20.34 | - |
| H5/H6 | A + 15 个 vec obj 用 10-26 头文件重编 | 33.39 | 22.20 | 67.61 |
| H7 | A + 10-26 的 mini_main.obj | 32.17 | 21.78 | 71.05 |
| g5 | 今天全量重建 428 TU | 29.66 | 22.28 | - |
- 交替 A/B/A/B（8K）：old6 35.80 / A 32.18 / A 32.08 / old6 35.83 ⇒ 差异真实。

## 结论
1. **IQ4 查表搬 smem 的改动 = -3.2 t/s（8K）**（H4），是单点最大负收益，已回退（ggml_bridge_vec.cuh 现为 10-26 版 .bak_ksunroll_20261027，32,099 B，含 10-16 的 iq3/iq4 正确性修复）。
2. 10-26 版 vec 内核比 11-03 版 AR +1.34，但 MTP -3.5（mtcols 对 T>1 有用）。
3. ksplit 的 kStageCols 改动与性能无关（H2/H6 两次都中性）；它只影响 dflash2 正确性。
4. mini_main（harness）与 decode_t1 obj 都不是原因（H7/H3）。
5. 剩余缺口 old6 - A = 8K +3.5 / 96K +3.6 / MTP +7.4，还必须来自那 34 个里的 **其余 19 个**：prompt.cu、causal_softmax_attention.cpp、draft.cpp、decode.cpp、linear_topk×3、context_kv_materialize、dynamic_grouped_conv、ggml_bridge.cu、gguf_linear.cpp。
   MTP +7.4 量级最大，最可疑的是 draft.cpp / decode.cpp（MTP 提案与验收路径）。这 19 个 obj 的 10-26 版本已被覆盖，只能靠回退源码重编来复现。

## 当前状态
- 生产二进制 = old6（193,540,096 B，sha256 A563ED6F...EAD8B），已恢复。
- 可复现候选：probe_h6.exe（33.39/22.20/67.61）、probe_gb.exe（32.17/21.78/71.05）。
- 源码现状：ggml_bridge_vec.cuh 已恢复 10-26 版；q8_ksplit_mma.cuh:129 已回退为 kPaddedStage ? kTileCols : ActiveCols；两处昨天修复中 GDN IQ4 已随头文件回退一并去掉。

## 下一步（按性价比）
1. 逐个回退这 19 个的 Nov-3 改动（优先 draft.cpp / decode.cpp），每次重编 + 三格测量，定位 MTP 的 +7.4。
2. 在没有定位完之前，不要把全量重建当基线出包。
3. 全定位完后写 BUILD-PROVENANCE.json（build/_prov.py 已备好）+ 8K/96K 双格闸门。