# 交接：多模态与 API 服务端（2026-11-09 收工）

## 对照结果（2026-11-10 已跑完：模型没问题，是我们的视觉路径有问题）

llama.cpp + mmproj 跑同一批图（同一批 `_req_*.json` 的 image data URL，max_tokens=80）：

| 用例 | 参考实现 | 我们的引擎 |
|---|---|---|
| quad4 四象限 | Red/Green/Blue/Yellow ✅ | 4/4 ✅（默认 scale 0.1 + hw swap） |
| big_tl 左上红块 | top-left ✅ | top-left ✅ |
| big_tr 右上红块 | top-right ✅ | top-left ❌ |
| big_bl 左下红块 | bottom-left ✅ | top-left ❌ |
| corner TL | top-left ✅ | top-left ✅ |
| corner_tr TR | top-right ✅ | top-left ❌ |
| bars 三色条 | Red, green, blue ✅ | black, red, green ❌ |
| red 纯红 | Red ✅ | Black ❌ |
| blue 纯蓝 | Blue ✅ | Gray ❌ |

参考 9/9、我们 3/9 ⇒ 视觉权重本身没问题，bug 在我们侧（塔数值或注入）。

### mmproj 加载坑（必踩）

`--mmproj "S:\NLP自然语言\mmproj-Qwen3.8-27B-BF16.gguf"` 报
`gguf_init_from_file: failed to open GGUF file ... (No such file or directory)` ——
**llama.cpp 在 Windows 上用 fopen 打开路径，非 ASCII 路径打不开**。
必须先复制到纯 ASCII 路径：`build\mmproj-qwen3.8-27b-bf16.gguf`（931,146,528 B）再传。

### mmproj 元信息（可直接当规格对照）

```
clip.vision.image_size = 768   patch_size = 16   embedding_length = 1152
block_count = 27   head_count = 16   feed_forward_length = 4304
projection_dim = 5120   spatial_merge_size = 2   use_gelu = 1
layer_norm_epsilon = 1e-06   is_deepstack_layers = 全 0
v.position_embd.weight = [1152, 2304]     (48x48 = 768/16)
v.blk.N.attn_qkv.weight = [1152, 3456]    (融合 QKV，无 q/k norm)
v.blk.N.ffn_up.weight = [1152, 4304]      ffn_down = [4304, 1152]
mm.0.weight = [4608, 4608]   mm.2.weight = [4608, 5120]
```

注意 `image_size = 768`：参考实现的位置编码网格是 48×48=2304（与我们 `[vision-pos] table=2304` 吻合），
但实际推理图是 448（28×28 patch）。

### 下一步（明天第一件事）

我们的塔残差 std 从层 17 起涨到 49，且必须靠 `NINFER_VISION_SCALE=0.1` 才能出正确颜色 ——
这个补偿本身就说明塔内数值已经错了。优先查三点：
1. `v.blk.N.attn_qkv` 拆成 q/k/v 的顺序（参考是融合 3456，我们分开三个参数，映射可能错位）；
2. `attn_out` / `ffn_down` 的残差与 norm 顺序（pre-norm vs post-norm）；
3. merger 的 `mm.0`/`mm.2` 与 gelu 的位置、以及 `v.post_ln` 是否被用上。

## 明天第一件事：跑 llama.cpp 视觉对照

mmproj 已确认存在（用户提供）：

- `S:\NLP自然语言\mmproj-Qwen3.8-27B-BF16.gguf` — 931,146,528 B（0.87 GB），2026-09-06

文本 GGUF（纯文本，866 个张量全是 `blk.*`）：`E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`（12.12 GB）

llama fork 支持视觉（`--help` 有 `--mmproj`、`--mmproj-offload`、`--image-min-tokens`、`--image-max-tokens`）：

- `D:\Qwen3-27B-Deploy-migrate\kvmem-rocm-beta2\kvmem-rocm-windows\bin\llama-kvmem-server.exe`

启动参考服务：

```
llama-kvmem-server.exe -m E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf `
  --mmproj "S:\NLP自然语言\mmproj-Qwen3.8-27B-BF16.gguf" -ngl 99 -c 8192 --port 18200
```

然后把同一批图发给上游：`build\_req_quad4.json`、`_req_big_tl.json`、`_req_big_tr.json`、`_req_big_bl.json`、
`_req_bars.json`、`_req_txt.json`。

**要判定的问题**：单目标定位弱，是模型本身能力如此，还是我们的视觉塔 / 注入方式有 bug。

## 服务端（已完成，未发布）

- 入口 `ninfer\apps\serve_mini\main.cpp`：OpenAI 兼容 `/health`、`/v1/models`、`/v1/chat/completions`；
  真流式（`ChunkQueue` + `SseSink`，实测 first_byte 0.03–0.05 s）；支持 `--vision 0|1`、`--api-key`、`--model-name`。
- 媒体解码 `ninfer\src\media\decode\decode_stub.cpp` 用 WIC 重写，支持 PNG/JPEG/GIF/BMP/TIFF
  （需要 `windowscodecs.lib` + `ole32.lib`，已用 `#pragma comment` 固定）。
- 构建：`python build\_compile_serve.py` → `python build\_mklib3.py` → `python build\_link_serve.py serve_mini.obj build\infer_serve_nordc.exe`
- 跑测：先把 `C:\Program Files\AMD\ROCm\7.2\bin` 加进 PATH；一图一进程验证脚本是 `build\_vsweep2.py`。

## 视觉链路：已修三个真 bug

1. **特征尺度**：视觉特征 std 3.06 vs 文本 embedding 0.012（250 倍）。新增 `ops::scale_bf16`
   （`ninfer\include\ninfer\ops\scale.h` + `ninfer\src\ops\launcher\scale.cu`），默认 0.1。
2. **M-RoPE 的 h/w 轴反了**：image token 的 h/w 改为从 0 起算并默认对调
   （`processor.cpp` 的 `assign_positions`），四象限图 **4/4 全对**。
3. **视觉工作区跨请求不清零**：第二张图起 NaN/退化，`4cc2f06` 在 `encode` 开头加 `cudaMemsetAsync`。

## 视觉现状（诚实口径）

- 图像确实进入 LLM（四象限颜色全对，不再是编造）
- 大尺度布局可读
- 单目标定位不稳：左上稳定、右上/左下不可靠；112 px 小目标完全读不出
- 变换判别（rot180 / vflip / hflip）找不到自洽的固定映射 ⇒ 不是坐标系偏转，倾向特征质量不足

## 待办

- `docs/VISION.md`：写清两个规格 bug、四组判别实验、可用性边界
- README 把视觉标为 experimental（`--vision 1` 显式开启）
- 文本链路跑四格 GATE 收尾；发布需用户另行授权
- `build\` 下大量未跟踪脚本（`_*.py` / `_*.bat` / `_req_*.json`）是实验产物，提交前要筛选

## 环境备忘

- 源码真树是 `D:\ninfer-hip-migrate\ninfer\...`；`infer` 是指向它的 junction，写入会落真树
- `build\_mklib3.py` 是 LINK-ONLY；改头文件必须 `python probe_rebuilt\full_rebuild.py`
- 直接跑 exe 缺 ROCm DLL 会 `0xC0000135`，必须加 PATH 或走 `run_capture.py`

## 当前提交

HEAD = `3a884a9`
