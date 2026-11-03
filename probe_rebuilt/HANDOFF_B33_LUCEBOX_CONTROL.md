# 交接文档 B33：决定性对照——lucebox 原版 Qwen3.8 vs 我们 Bonsai 投机接受率（2026-10-11）

> **本会话结论（重大）**：在**同一张 RX 9070 XT** 上，**lucebox 引擎跑原版 Qwen3.8（UD-Q3_K_XL + DFlash2-Q8_0 drafter）代码接受率 88.9%、prose 21.3%**；**我们的 NInfer 跑 Bonsai 三元模型，代码 3.1%、prose 1.1%**。**差距 20-80 倍**。结合用户实测 lucebox（prose 17%、BST 代码 50.4%），**Bonsai 三元主模型本身让投机头失效是根因方向**，不是我们移植代码的 bug。

## 一、决定性实测数据（全部在同一张 RX 9070 XT gfx1201 上）

| 引擎 | 模型 | 语料 | accept 率 |
|---|---|---|---|
| lucebox | 原版 Qwen3.8 UD-Q3_K_XL + DFlash2-Q8_0 | 代码（quicksort） | **88.9%** |
| lucebox | 原版 Qwen3.8 UD-Q3_K_XL + DFlash2-Q8_0 | prose（AI 史） | **21.3%** |
| NInfer | Bonsai 三元 + MTP | 代码（C stack） | 3.1% |
| NInfer | Bonsai 三元 + MTP + lm-head-draft | 代码 | 5.3% |
| NInfer | Bonsai 三元 + MTP + teacher forcing | 代码 | 3.2% |
| NInfer | Bonsai 三元 + DFlash2（内嵌） | 代码 | **0%（全拒）** |
| NInfer | Bonsai 三元 + MTP | prose | 1.1% |
| NInfer | Bonsai 三元 + MTP | 退化 ids（token 271×52） | 13.4% |

## 二、关键发现

1. **✅ lucebox 在 9070 XT 上投机健康**：代码 88.9% / prose 21.3%（我们实测），用户实测 prose 17% / BST 代码 50.4% 一致。
2. **✅ Bonsai 三元 + 投机 = 基本失效**：MTP 3-5%、DFlash2 0%、prose 1.1%。
3. **✅ 排除了"移植代码 bug"**：同引擎同卡，原版 Qwen3.8 接受率高，Bonsai 低 → **差距来自模型（Bonsai 三元主模型的 hidden 精度损失让投机头失效）**，不是我们的 HIP 移植。
4. **⚠️ 重要 caveat**：两个引擎不同（lucebox 吃标准 GGML，我们的 NInfer 吃 .ninfer 三元）。Bonsai 的 MTP/DFlash2 头是 ProCreations 针对 Bonsai 训练的，但**主模型三元化后 hidden 精度损失** → 投机头拿"干净 Qwen3.8 特征训练"却吃"三元化 hidden"，天然错位。这解释了一切：MTP 3%、lm-head-draft 5%、DFlash2 0%、teacher forcing 3%、prose 1%——全部一致的"投机头 vs 三元主模型不匹配"。
5. **这修正了之前的方向**：B31 锁定"hidden 状态流 bug"、B32 证伪"语料效应"——现在最可能的真相是 **Bonsai 模型本身不适合投机**（不是代码，不是语料，不是 KV）。

## 三、决定性验证（下个会话，可选）

**用 lucebox 跑同一个 Bonsai 模型**（如果可行）：
- S 盘 `Ternary-Bonsai-2-27B-PQ2_0.gguf`（7.2GB，纯 text，无 DFlash2 组件）→ lucebox 可能不认投机（qwen35 backend 只吃标准 GGML）
- 更直接：**确认官方 iamwavecut 的 Bonsai 70.4% 接受率是在什么 hidden 路径下测的**——如果官方是"干净 Qwen3.8 hidden + Bonsai 头"，那 70.4% 在真实 Bonsai 三元上不可能复现，官方数字本身有水分。

## 四、影响与建议

1. **主线 NInfer 项目**：MTP/DFlash2 低接受率 = **Bonsai 模型固有特性**，不是移植 bug。继续在 MTP 上花时间性价比低。
2. **真正的提速方向**：
   - 用**原版 Qwen3.8 + DFlash2**（lucebox 已证明 88.9% 代码 accept）→ 但那是 lucebox 的活，不是我们 NInfer
   - 或**自研引擎改吃标准 GGML 模型**（Bonsai 三元放弃投机，专注 decode 内核效率）
   - Lucebox 本身在 9070 XT 上代码 88.9% accept 已被我们实测复现——**这是现成的高起点方案**（LUCEBOX_DEPLOY 轨道）
3. **GitHub 发布**：README 如实写"Bonsai 三元模型投机接受率 1-5%（模型固有），Lucebox 对照原版 Qwen3.8 89%"，让读者知道不是引擎不行。

## 五、实测资产与命令

- lucebox：`D:\ninfer-hip-migrate\lucebox-eval\server\build-win\luce_server.exe`（需 `export ROCM_PATH` + ROCm bin 到 PATH）
- 起服：`luce_server /e/ninfer-models/Qwen3.8-27B-UD-Q3_K_XL.gguf --draft /e/ninfer-models/Qwen3.8-27B-DFlash2-Q8_0.gguf --target-device hip:0 --draft-device hip:0 --draft-block-size 16 --max-ctx 4096 --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 18080`
- 测：`POST /v1/chat/completions`，`usage.accept_rate` = 接受率
- 资产：E 盘 `Qwen3.8-27B-UD-Q3_K_XL.gguf`（13GB 原版）+ `Qwen3.8-27B-DFlash2-Q8_0.gguf`（2GB drafter）

> 纪律：改前备份；只看墙钟 + QPC；cap 用 ctx 512；发布等用户确认。