# 视觉塔状态（2026-11-10 夜）

本文件记录"为什么多模态定位不准"这一轮排查得到的**可复用结论**，供后续接手的人从正确的位置继续。

## 1. 唯一的量化判据

不看回答对错，先看同一场景换一张图后**塔输出有多大差别**：

```
跑到 build\vd_red、build\vd_blue 两个目录
p = NINFER_VISION_DUMP=<dir>
rel = mean|a-b| / mean|a|      # 只看 merged_out（27 层塔 + 合并层之后的最终特征）
```

- 基线（artifact 自带视觉权重）：`merged_out` 红/蓝相对差 **0.0081**，两张互补色图的特征余弦相似度 **1.0000**
- 这就是"塔把图像抹平了"的定量证据：输入差 1.10，走完 27 层只剩 0.008

逐阶段 dump（同一批图）：

| 阶段 | 均值 | 红/蓝相对差 |
|---|---|---|
| `patches_in` | -0.294 | 1.099 |
| `emb_pre` | -0.103 | 0.845 |
| `l0_qkv` | -0.031 | 0.203 |
| `l0_attn_out` | -0.004 | 0.031 |
| `l0_x_attn` | -0.107 | 0.622 |
| `l0_up` | -2.400 | 0.136 |
| `tower_out` | 1.616 (std 48.9) | 0.019 |
| `merged_out` | -0.099 | 0.008 |

## 2. 已经被排除的因素

| 假设 | 结论 | 证据 |
|---|---|---|
| 分辨率 | 排除 | 448 与 768 两档同样错 |
| 解码 / 通道 / 归一化 | 排除 | `[vision] grid=28x28 resized=448x448 rgb_mean=127.5/127.5/63.8`，与四象限理论均值逐位吻合 |
| 位置插值 | 排除 | `config.cpp:198` 的 `side=sqrt(2304)=48`；`vision_control.cpp:173-188` 的 `i*(side-1)/(size-1)` 与四角权重等于 HF `fast_pos_embed_interpolate` |
| 注意力 | 排除 | `NINFER_VISION_SEG1=1`（每 token 只自注意力）后塌缩幅度不变（0.0194 → 0.0178） |
| 通道顺序 | 非主因 | 六种置换（`NINFER_MEDIA_CHANNEL=rgb/rbg/grb/gbr/brg/bgr`）中 `rbg`、`brg` 能让三色竖条答对，但定位仍错 |
| 采样 / 温度 | 排除 | `temperature=0`、`top_k=1`、固定 seed，同一图重复跑结果完全一致 |

## 3. 四个实验开关（默认全关）

| 环境变量 | 作用 | 单独效果（`merged_out` 红蓝相对差） |
|---|---|---|
| `NINFER_VISION_WEIGHTS=build/vision-bf16` | 用官方 mmproj 的线性层权重覆盖 artifact | 与下一项合用才有意义 |
| `NINFER_VISION_NORM_FIX=1` | norm2 强制 weight=1、bias=0 | 0.0081 → 0.0336 |
| `NINFER_VISION_FC1_BIAS_ZERO=1` | 去掉 `fc1_bias`（artifact 里是 −2.42，mmproj 是 0.011） | 单独无改善 |
| `NINFER_VISION_MERGER_NORM_UNIT=1` | 合并前那层 LayerNorm 单位化 | 与上面几项合用 |

**四项同时打开**：0.0081 → **0.3102（38×）**，`red` 首次答对（"Red"）。但九图整体并未改善（仍是 4/9，只是错法不同），所以这些开关保持默认关闭。

## 4. artifact 与官方 mmproj 的权重不一致（待复核）

| 张量 | artifact | mmproj |
|---|---|---|
| `norm1_weight` / `ln1.weight` | mean 0.4663, std 0.79 | mean 0.002, std 0.015 |
| `norm2_weight`（layer 23） | mean 11.498 | 同量级噪声 |
| `mlp/fc1_bias` / `ffn_up.bias` | mean −2.42, [−9.44, 0.73] | mean 0.000, std 0.011 |

**但这组比对目前不可信**：artifact 的视觉张量是量化存储，例如
`vision/patch_embedding` → `{"shape":[1152,1536],"format":"q6_g64_fp16","layout":"row_split_k128_v1","bytes":1382400}`，
而 `build\_vcmp.py` 的 `Artifact.bf16()` 一律按 bf16 读，会读出 NaN、元素数还翻倍。
另外形状本身就不同（artifact 1152×1536 = 3 通道 × 2 帧 × 16×16；mmproj 1152×768 = 3 通道 × 16×16），
说明两者对 `temporal_patch_size` 的口径可能不同。

## 5. 建议的下一步（按性价比）

1. 让 `_vcmp.py` 按 `format` 分支解 `q6_g64_fp16` 等量化格式，再重跑 §4 的三项比对；
2. 若 artifact 确实不是从 mmproj 转来的，直接用 mmproj 重建整个视觉分量（`build\_mkvision_bf16.py` 已能导出线性层，需补 norm / bias / patch_embedding）；
3. 若确认是同一份权重，则重点查 `temporal_patch_size=2` 的卷积口径（两帧是否应求和/取均值而不是拼接）。

## 4.1 artifact 缺了 post_ln（已确认的转换缺陷）

`mmproj` 里有 `v.post_ln.weight` / `v.post_ln.bias`（都是 delta 形态：mean ≈ −0.0006、std ≈ 0.012，
与其它 LayerNorm 一致，需按 `1+w` 使用），**artifact 里根本没有这个张量**——
`vision/` 顶层只有 `patch_embedding`、`patch_embedding_bias`、`position_embedding`、
`merger/{norm_weight,norm_bias,fc1,fc1_bias,fc2,fc2_bias}` 九项。

后果：塔的最后一层输出没有做收尾 LayerNorm，`tower_out` std ≈ 19.9、`merged_out` 出现 −544 这种
极值，语言模型侧被这些离群值主导，于是对纯色图给出 "White"/"Black" 这类空描述。

已实现（默认关闭）：
- `build\_mkvision_bf16.py` 现在会导出 `vision/post_ln_weight`、`vision/post_ln_bias`；
- `vision.cpp` 的覆盖加载器认得这两个名字（weight 自动 `+1`，分配 device 缓冲）；
- 前向里只有在 `NINFER_VISION_POST_LN=1` 时才启用（见下节：打开后反而更差，说明单补 post_ln 不够）。

## 4.2 覆盖加载器现在支持的张量（manifest 名）

| 名字 | 来源 | 说明 |
|---|---|---|
| `vision/layers/<i>/attention/qkv` | `v.blk.<i>.attn_qkv.weight` | 线性层 |
| `vision/layers/<i>/attention/output` | `v.blk.<i>.attn_out.weight` | 线性层 |
| `vision/layers/<i>/mlp/fc1` / `mlp/fc2` | `v.blk.<i>.ffn_up/down.weight` | 线性层 |
| `vision/layers/<i>/norm1_weight` / `norm1_bias` / `norm2_weight` / `norm2_bias` | `v.blk.<i>.ln1/ln2.*` | weight 自动 `+1` |
| `vision/layers/<i>/attention/qkv_bias` / `output_bias` | `v.blk.<i>.attn_qkv/attn_out.bias` | 原样拷贝 |
| `vision/layers/<i>/mlp/fc1_bias` / `fc2_bias` | `v.blk.<i>.ffn_up/down.bias` | 原样拷贝 |
| `vision/merger/fc1` / `fc2` | `mm.0.weight` / `mm.2.weight` | 线性层 |
| `vision/post_ln_weight` / `post_ln_bias` | `v.post_ln.*` | weight 自动 `+1`，需 `NINFER_VISION_POST_LN=1` 才生效 |

导出脚本：`python build\_mkvision_bf16.py`（328 个张量、0.913 GB，落到 `build/vision-bf16`），
启用：`NINFER_VISION_WEIGHTS=D:\ninfer-hip-migrate\build\vision-bf16`（**必须带 n 的路径**）。

## 4.3 关键教训：`NINFER_VISION_SCALE` 默认 0.1，写成 1.0 会毁掉所有实验

`vision.cpp` 里 `factor = scale_env ? strtof(...) : 0.1F`。我此前多轮把 `NINFER_VISION_SCALE=1.0`
当作"用真实权重"，实际上是把特征放大十倍灌进语言模型，答案退化成 "White"/"Black"，
导致一整天里"开了某开关更差"的结论有相当一部分是假阴性。**以后所有 A/B 都用默认 0.1。**

## 4.4 dump 里 patch 的顺序（分析 dump 必读）

`patches_in` 的 784 个 patch **不是行主序**，而是 `(block_y, block_x, merge_y, merge_x)`：
`idx = ((block_y*14 + block_x)*2 + merge_y)*2 + merge_x`，其中 `grid_y = block_y*2 + merge_y`、
`grid_x = block_x*2 + merge_x`。按行主序去解读会得出"整行同色"的错觉（我踩过）。
按正确顺序抽样后，`quad4` 四象限颜色与 `half`（左红右蓝）**全部与真值一致**，
证明解码/缩放/patchify 链路完全正确。

## 4.5 参照实现（oracle）现在可随时启动

```powershell
$env:PATH="D:\Qwen3-27B-Deploy-migrate\kvmem-rocm-beta2\kvmem-rocm-windows\bin;"+$env:PATH
llama-kvmem-server.exe -m E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf `
  -mm D:\ninfer-hip-migrate\build\mmproj-qwen3.8-27b-bf16.gguf `
  --device ROCm0 -ngl 99 --load-mode none --port 18200 -c 16384 -b 1024 -n 64
```
`mmproj` 路径必须是 ASCII（`S:\NLP自然语言\...` 会被 llama 读失败）。
实测参照结果：`red→Red`、`blue→Blue`、`quad4→Red Green Blue Yellow`、`bars→red, green, blue`、
`big_tl→top-left`、`big_tr→top-right`、`corner_tr→top-right`（7/7 全对）。
用 `build\_req_<case>.json` 直接 POST 到 `http://127.0.0.1:18200/v1/chat/completions`。

## 6. 追加实验（同日更晚，均为单次九图，均无效）

| 实验 | 结果 |
|---|---|
| `NINFER_VISION_EMB_SCALE=0.5`（把两帧卷积和平均回来） | 更差：`quad4` 四色全乱、`big_tl`/`big_tr` 描述成"黑底白字"、`red`→Blue |
| `NINFER_MEDIA_CHANNEL=rbg` / `brg` 等六种置换 | 三色竖条能答对，但 `big_tr`/`corner_tr` 报"看不到红方块"，`quad4` 左列红蓝互换 |
| `NINFER_VISION_SEG1=1`（关跨 patch 注意力） | 塌缩幅度不变，排除注意力 |
| `NINFER_VISION_NORM_PLUS_ONE=1`（LN 用 1+w） | 0.0108，无效 |

结论：默认权重仍是九图最好的一档（4/9），上述开关全部保持默认关闭。

## 8. 明天从这里开始（2026-11-11）

1. **先把测法固定**：`build\_req_half.json` 等请求体没写采样参数，同一配置连跑三次得到
   white / black / black。所有对照实验前必须先设 `temperature=0`（或固定 seed），否则
   "连跑两次对"不能算通过。
2. **离群值来源**：`merged_out` 在 `post_ln` 打开后 min 反而到 −752。下一步按张量逐个量：
   `position_embedding`（[1152,2304]，量级）→ patch+pos 相加后的 `emb_pre` 分布 →
   最后一块的 `tower_out`（当前 std 19.9）。若 `tower_out` 已经爆，问题在塔内；
   若 `tower_out` 正常而合并后爆，问题在 merger 的 LayerNorm 输入口径。
3. **等价性验证的替代路径**：llama 能答对但拿不到中间张量；可以考虑用 `build\_mkvision_bf16.py`
   导出的 328 个张量在 numpy 里把 27 层塔重算一遍（每层 196 token、1152 维，成本很低），
   与引擎 dump 的 `l0_qkv`、`tower_out` 逐层对拍，就能定位到哪一层开始分叉。
4. 视觉修好之前，服务端/多模态**不做发布**（发布需用户单独授权）。

## 9. 相关提交（续）

- `a157b32`/`fedf218` `docs/VISION_STATE.md` 建立并补实验记录
- `26cf917`/`304f1bf` 导出并加载 post_ln（`NINFER_VISION_POST_LN` 门控，默认关）


- `27ccfd5` 保留 `tower_out` dump 与三个 norm/bias 开关
- `18bdd19` `NINFER_MEDIA_CHANNEL` 支持六种通道置换
- `46f131d` `docs/VISION.md`（用法 / 请求体 / 环境变量表 / 已知限制）
