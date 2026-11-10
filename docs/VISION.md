# 视觉（多模态）现状

本文件记录视觉通路的实现、实测能力与已知限制。判断标准是"和 llama.cpp 参考实现
（同一 GGUF 文本权重 + 同一份 mmproj）在同图同 prompt 下的对照"。

## 1. 怎么用

```
infer_serve_nordc.exe <模型.ninfer> --ctx 8192 --kv rk4v4-e8 --port 8099
```

请求体走 OpenAI 兼容格式，`messages[].content` 里放 `image_url`，data URL 或 http URL 都支持：

```json
{"model":"ninfer-qwen3","max_tokens":80,
 "messages":[{"role":"user","content":[
   {"type":"text","text":"Which corner is the red square in? Answer with one of: top-left, top-right, bottom-left, bottom-right."},
   {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}
```

可用的环境变量：

| 变量 | 作用 |
|---|---|
| `NINFER_VISION_WEIGHTS=<dir>` | 用 mmproj 导出的 bf16 权重覆盖视觉塔线性层（见 §4） |
| `NINFER_VISION_SCALE=<f>` | merger 输出缩放，q4 权重下 0.1，bf16 权重下 1.0 |
| `NINFER_VISION_TSTEP=grid` | 回到"图像后文本游标跳整格"的旧行为 |
| `NINFER_VISION_HW_SWAP=0` | 关闭 h/w 轴对调 |
| `NINFER_VISION_NAN=1` / `NINFER_VISION_TRACE=1` / `NINFER_VISION_DUMP=<dir>` | 诊断 |

## 2. 已核实正确的部分

- **图像进入 LLM**：图像被切成 28×28 patch、合成 14×14=196 个视觉 token，正确插入 `<|vision_start|>…<|image_pad|>×196…<|vision_end|>` 之间。
- **预处理**：解码 → 等比缩放 → `(v/255-0.5)/0.5` → patch 展开，与参考实现逐值一致
  （引擎 `patches_in` 与 numpy 重建 **corr = 1.0000**）。
- **位置编码**：M-RoPE 的 t 恒定、h/w 从 0 起算各 0..13，2D RoPE 与参考公式一致
  （`swap_axes` 两种取法都能复现引擎 layer-0 注意力，**corr 0.96**）。
- **LayerNorm**：以引擎 `emb_pre` 为输入复算 `l0_norm1`，**corr 0.9992**。
- **跨请求隔离**：视觉工作区在每次 encode 前清零（`cudaMemsetAsync`），同一进程连发多图结果稳定。
- **纯色 / 大色块 / 三色竖条 / 四象限**：全部答对。

## 3. 已知限制（未修）

九图对照：llama.cpp + mmproj **9/9**，本引擎 **4/9**。

| 用例 | llama | 本引擎 |
|---|---|---|
| 四象限（大块） | ✅ | ✅ |
| 三色竖条 | ✅ | ✅ |
| 左上 / 左下红块 | ✅ | ✅ |
| **右上红块（448 与 768 两档）** | ✅ | ❌ `top-left` / `bottom-left` |
| 右上角块 | ✅ | ❌ `top-left` |
| 纯红 / 纯蓝 | ✅ | ❌ `black` |

形态是"**左半边正确、右半边被读成左边**"，与分辨率、采样、位置插值约定、
RoPE 轴序、`NINFER_VISION_SCALE` 都无关（这些都已逐项排除）。塔内数学已用 numpy
逐算子复现（patch 1.000 / LN 0.999 / layer-0 注意力 0.96），因此剩余差异不在这几处，
怀疑集中在 27 层 ViT 后续层的数值路径或视觉 token 与文本 embedding 的注入尺度。

## 4. bf16 权重档（可选，实验性）

视觉线性层在 artifact 里是 4~6 bit 量化（`q4/q5/q6_g64_fp16`），相对误差 42%~59%。
mmproj 里有同一套权重的 bf16 版本，`build/_mkvision_bf16.py` 可导出成交错裸文件：

```
python build\_mkvision_bf16.py        # 产出 build/vision-bf16/*.bf16 + manifest.tsv
```

设 `NINFER_VISION_WEIGHTS=D:\ninfer-hip-migrate\build\vision-bf16` + `NINFER_VISION_SCALE=1.0`
即可启用。效果：四象限与三色条由错转对，但右上定位仍错，纯色图仍答 `black`。

注意：
- **路径必须用 `D:\ninfer-hip-migrate`（带 n）**，用别名路径时进程内 `fopen` 会静默失败，
  manifest 读成 0 行、覆盖悄悄不生效。
- `vision/patch_embedding` 的 bf16 覆盖默认**不启用**（manifest 里不放这一行）：
  启用后 `quad4` 的红蓝会整体对调，而它与 artifact 的 q6 权重相关 0.998，
  说明问题在输入通道列序而不在权重数值，尚未定位。

## 5. 构建与回归

```
python build\_compile_cu.py <rel.cu>              # .cu
python probe_rebuilt\compile_one.py <rel.cpp>     # .cpp（过滤 ^rc=|error C）
python build\_mklib3.py                            # 打包（LINK-ONLY，改头文件要 full_rebuild.py）
$env:NINFER_NORDC="1"; python build\_link_serve.py serve_mini.obj build\infer_serve_nordc.exe
python build\_gate.py --arms 8k,96k,mtp            # 文本回归门禁
```

改过 `kv_store.h` 等头文件时必须 `python probe_rebuilt\full_rebuild.py`
（否则增量 lib 会混旧目标文件，出现"假绿/假红"）。
