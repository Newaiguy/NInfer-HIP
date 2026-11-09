# 交接：多模态与 API 服务端（2026-11-09 收工）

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
