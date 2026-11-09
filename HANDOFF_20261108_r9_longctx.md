# 交接：r9 长上下文攻坚（2026-11-08 收工）

## 一句话现状

**96K 以内全部打通且验证充分；192K 首次实测撞上 `KV address-space handle is stale`，诊断已植入、全量重编正在跑，明天拿到那一行日志即可定位。**

## 今天的成果（已提交，HEAD = `38934cf`）

| 提交 | 内容 |
|---|---|
`0e8ac43` | verify 注意力 envelope 改紧凑坐标（下界夹 1，0 是内核哨兵）
`9ee35a7` | MTP 配额按 `resident_entitlement_tokens` + backend 映射紧凑
`c2110ed` | backend 提交前沿紧凑 + 夹顶
`463c5d8` | 投机缓存跟主 KV 一起 `slide_prefix_pages`
`e6c82ec`/`9215f62` | `commit_sequence_kv` / `destructive_truncate` 紧凑化
`6496f5f` | **verify 的 RoPE 用绝对位置**（窗口只改扫哪些槽，不改旋转相位）
`5810f1b` | 滑动前把草稿行加宽到主行同宽
`df281b7` | 滑动时不重置 `mtp_kv_valid`（它是对绝对坐标）
`f246854` | 草稿刷新必须先存后还原 `schedule_state.text_kv_base`
`fbf840b` | 撤掉"窗口模式自动禁用 MTP"的守卫，组合默认可用
`38934cf` | 召回块以峰为中心对称展开

**关键 bug 修复（都带对照证据）**
- 召回覆盖活跃窗口页 → 加闸门 `if (archived < want) return;`。证据：16K@12288 关召回精确 51.6 t/s、开召回跑飞；加闸门后恢复 51.2 t/s。
- 接受率 0.57 的真因是重放改写目标 KV 而草稿行仍是旧产物；跳过桥接无效（仍 0.57）。

## 当前可交付状态

**门禁（GATE: PASS）**
```
8k   decode 35.34  prefill 943.7   +5.0% / +0.7%
96k  decode 24.57  prefill 422.9   +1.2% / -0.1%
mtp  decode 80.17  prefill 849.5   +2.9% / -1.3%
```

**组合矩阵（`--resident-tokens X --kv-retrieval 1 --spec mtp --draft-tokens 2`，无任何 env）**

| 用例 | 窗口 | 结果 | decode |
|---|---|---|---|
| hh16k | 8192 | 逐 token 精确 | 53.2 |
| hh16k | 12288 | 逐 token 精确 | 51.2 |
| hh32k | 12288 | 逐 token 精确 | 42.7 |
| hh32k | 16384 | 逐 token 精确 | 48.9 |
| hh32k | 8192 / 20480 | 内容正确（口令命中），终止符 248044 vs 248046 | 37.9 / 47.2 |
| hh64k | 16384 | 同上 | 30.6 |

## 当前阻塞（明天的活）

### 1. 192K：`error: KV address-space handle is stale`（P0）
- 已排除：与召回无关（关召回仍报）、与 MTP 无关（没开 MTP，`sequence.kv->backend` 不存在）⇒ 失效的是**主文本 KV 句柄**
- 失败位置：`[win] trim main=0 window_base=0 shift=0 -> compact=0` 之后**立刻**报错，第一个 chunk 就挂
- 代码事实：`valid()` = `owner_==this && index_<size && 代际相等`（`kv_store.h:889`）；代际号**只**在 `release()` 里推进（`kv_store.h:1772`）；全仓只有两条释放路径 `release_sequence_kv_strict` / `release_active_sequence_kv_strict`（`context.cpp:2066/2083`），都紧跟 `sequence.kv.reset()`
- 已植入诊断（**未提交，在工作树**）：`kv_store.h` 的 `require()` 里受 `NINFER_KV_STALE_TRACE` 门控，打印 `index / size / gen / live_gen / owner_ok`
- 正在跑：`probe_rebuilt\full_rebuild.py` → `_mklib3.py` → `link_exe.py` → 192K 复现（后台 job `pwsh-301`）

### 2. 256K 语料超限（P1）
`error: prepared prompt exceeds Engine max_context 262144`。语料要缩到 ~240K（`build\_mkcorpus.py` 的 `k` 从 256 改 240，或改比例）。

### 3. 归档 > 4 GB（P1）
`cudaMallocHost` 单次 pin 上限：4096 MiB 成功、6144 MiB `hipErrorOutOfMemory`（进程静默退出）。262K 全量归档需 4.7 GB ⇒ 要**分块分配**（如 16 × 512 MiB 拼逻辑 arena）。

### 4. 末位终止符对齐（P2）
248044 vs 248046。已证：明文口令正确、11 个 token 全对、`finish=3` 正常 EOS；对称块改法零效果 ⇒ 根因是重放那次前向的 logits 取代原始前向。要彻底对齐需让重放只写 KV 不产 logits——但那会让采样用召回前的 logits，答案反而错。**取舍不可消除，需你定基调**。

### 5. 128k 门禁臂 + 长稳压测（P2）
`build\_gate.py` 有第四臂 `tasks_true128k.txt`（ctx 131072, max-new 6）这轮没跑；长稳压测 = 连续跑多轮 96K/192K 看显存/速度漂移（96k 曾因显存贴边掉 51%，正是这类问题）。

## 命令速查

```powershell
cd D:\ninfer-hip-migrate
$env:PYTHONIOENCODING="utf-8"          # 必须，否则编译器报错被 GBK 吞掉

# 单 TU
python probe_rebuilt\compile_one.py models/qwen3_5/program/storage/context.cpp   # 过滤 ^rc=|error C
python build\_compile_cu.py models/qwen3_5/program/storage/kv_retrieval.cu       # 看 ^rc=
python probe_rebuilt\compile_abs.py "<abs>\mini_main.cpp" mini_main.obj

# 全量重编（改了 kv_store.h 这类核心头才需要，约 25-40 分钟）
python probe_rebuilt\full_rebuild.py

# 打包 + 链接
python build\_mklib3.py                 # 只打包，不重编！输出 lib bytes=
$env:NINFER_NORDC="1"; python probe_rebuilt\link_exe.py

# 门禁 / 单跑
python build\_gate.py --arms 8k,96k,mtp
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer `
  --tasks tasks_hh192k.txt --ctx 196608 --max-new 4 --kv rk4v4-e8 --resident-tokens 49152
```

**路径铁律**：真源码树是 `D:\ninfer-hip-migrate\ninfer\src\...`（带 n）；写成 `infer` 会 `os error 3`。
**构建陷阱**：`_mklib3.py` 只打包不编译；链接失败会静默留下旧 exe，必须核对 `lib`/`exe` 时间戳。

## 显存账（16 GB 卡）

int4 KV = 17,920 B/token；权重约 12.5 GB，剩给 KV 约 **2.3 GB**（超了不报错，直接掉慢路径）。

| 窗口 | 主 KV | +MTP 草稿行 | 合计 |
|---|---|---|---|
20480 | 0.37 | 0.37 | 0.73 |
32768 | 0.59 | 0.59 | 1.17 |
49152 | 0.88 | 0.88 | 1.76 |
65536 | 1.17 | 1.17 | 2.35（贴边）|
98304 | 1.76 | 1.76 | 3.52（超）|

⇒ 开 MTP 安全区 32768~49152；不开 MTP 可到 65536~98304。

## 明天第一步

1. 收 `pwsh-301` 的输出，读 `[kv-stale]` 那行，区分"index 越界"还是"代际不匹配"
2. 若是代际不匹配 → 在 `ensure_sequence_kv_mapped` / `commit_sequence_kv` 入口统一 refresh `sequence.kv` 句柄，而不是逐处打补丁
3. 修好后立即跑 192K（窗口 49152 / 65536 两档）× needle 50% / 90%
4. 再动归档分块（解 4 GB 限制），然后 256K

---

## 补充（2026-11-09 上午实测，重要）

### 192K 纯全上下文根本不可行（与我们的改动无关）
```
error: requested Engine runtime reservation requires 4096680960 bytes, but only 3813343232 bytes
are available for runtime capacity; the largest capacity this device can hold is about 183010 tokens or less
```
⇒ 这张卡 + 这个量化格式，引擎自身上限约 **183,010 token**。所以 192K/262K **必须**走窗口。

### 窗口路径的边界（新数据，失败点比预想低）
| prompt | ctx | 窗口 | 结果 |
|---|---|---|---|
| 64,974 | 262144 | 16384 | ✅ |
| 98,182 | 262144 | 32768 | ✅ |
| 98,182 | **131072** | 32768 | ❌ handle is stale |
| ~128K | 262144 | 32768 | ❌ handle is stale |
| 196,608 | 196608 | 24576/32768/49152 | ❌ handle is stale |

⇒ **`--ctx` 本身也是变量**：同一条 98K prompt，ctx 262144 正常、ctx 131072 就崩。触发点不是单纯 prompt 长度，而是"容量规划 → 地址空间增长/重建"这条路径。

### 诊断进展
- `kv_store.h` 两个 `require()` 重载都加了 `NINFER_KV_STALE_TRACE`（已提交 `bf0e601`）
- **打开 trace 变成 `rc=3221225477`（ACCESS_VIOLATION）**而非打印一行 ⇒ 抛错处 `this`（地址空间管理器）**已析构**，句柄 `owner_` 悬垂 ⇒ **use-after-free**，不是索引回收
- 下一步：查谁在长上下文/大 ctx 下重建了地址空间管理器（`ensure_mapped_to_tokens` 增长 / program 重建），修生命周期

### 结论
- 96K 以内可交付，门禁全绿
- 98K 是窗口路径实际上限（ctx 需 ≥ 262144）
- 128K 以上撞 use-after-free，必须先修生命周期

## 13. r9 收尾结果（2026-11-09）

- **窗口路径全尺寸失效的根因**：`context.cpp::ensure_sequence_kv_mapped()` 解引用空的
  `sequence.kv->backend`（普通请求没有投机缓存），拿到垃圾句柄后抛
  `KV address-space handle is stale`。加 `has_value()` 判断即修复（`a52ca3b`）。
- **假绿教训**：`build/_mklib3.py` 是 LINK-ONLY，改头文件必须 `full_rebuild.py`；
  此前所有“窗口可用”的数字都是增量 lib 混旧目标文件。
- **推荐档位实测**（窗口 32768 + 归档 3072 + 召回 + MTP2，全部逐 token 正确）：
  98K 556.0/35.4、128K（130,700）544.3/34.4、192K（196,427）535.7/33.8。
- **窗口下限**：192K 语料上 16384 会先复读噪声再补答案（683.9/42.7），不可用；
  长上下文一律 >= 32768。
- **与 llama.cpp kvmem 同机对比**：192K 档 prefill +59%、decode +52%（见 _pub_r8/docs/KVMEM.md §8）。
- **已知问题（P3，暂不修）**：召回生效档位末位停止符可能为 248044 而非 248046；
  两者同属停止集（`finish=3=StopToken`），正文/速度无影响，详见 _pub_r8/docs/KVMEM.md §10。
- **发布**：pre-r9 已推送 GitHub（`5265699`），Release `v0.1.0-pre-r9` 附
  `ninfer_mini_nordc.exe`（191,730,688 B，
  sha256 `5ae3816e517284efa007d0a46bac08e5986c614f889613739cc050e2c4cdf7ed`）。

## 14. 多模态：视觉塔参数异常（2026-11-09）

现象：文本/流式/接口全正常；图像可解码入 prompt（448x448 -> 196 视觉 token + 25 文本 = 221），但模型对纯红图与纯蓝图都回答 "Black"，三色条答 "black, white, gray"。

已排除（逐项实测）：
- 解码/缩放/颜色：`[vision] grid=28x28 rgb_mean=230/20/20`（红）与 `20/20/230`（蓝），patchify 后 `c0/c1/c2` 完全镜像，正确。
- patch embedding、pos-embed、merger、多模态 token 拼接（`[vision-splice]` 196 列 = 14x14，`<|vision_start|>/<|image_pad|>/<|vision_end|>` 齐备）、`ops::scatter` 语义。
- LayerNorm 数学与内核：`NINFER_LN_GENERIC=1` 走通用内核结果逐位一致；Welford 顺序正确。
- 加载路径：`b.direct(...)` 只是 `parameter(..., QType::BF16)` 的薄封装，`binder.values()` 会做 dtype 转换，不是 FP32/BF16 错位。
- 转换器 `shensanshu\ambolio-base\tools\convert\qwen3_6_27b\convert.py` 只处理 config，不搬运张量；仓库内没有写 `norm2_weight` 的打包器。

根因（数据指向）：`vision/layers/14..26/norm2_{weight,bias}` 被同倍率放大。
```
layer=0   weight 1.917  bias std 0.2444 mean  0.0062
layer=13  weight 1.204  bias std 0.3014 mean -0.0035
layer=23  weight 11.498 bias std 3.1428 mean -0.1836
layer=26  weight 6.296  bias std 1.9829 mean -0.1856
```
同层 `norm1` 是正常的 LN 增益（0.47 -> 1.35）。LN bias 训练后稳定在 ±0.2，不会与 weight 同步涨 13 倍；`bias_std/weight_mean ≈ 0.27` 在 27 层几乎恒定 ⇒ 有 per-layer 系数 k 被折进 pre-norm 参数，而下游 `fc1` 没有 1/k 补偿。

后果（机制已量化）：残差方差层 0-17 从 0.19 平稳涨到 1.68，**层 18 起每层 x3~4**，末层方差 2442（std≈49）。bf16 在量级 49 上 ULP≈0.25，而红蓝图的内容差仅约 0.1 ⇒ 被舍入抹掉，两图同答 "Black"。MLP 两级放大实测：`up`（gelu(fc1(h))）0.43→3.0，`fc2` 再放大 3~6 倍，`down/x ≈ 0.29`。

下一步（两条，判据明确）：
1. 打印 `layer.fc1`（量化权重，`{intermediate, h}`，输入 `mlp_input`）在层 0/16/24 的实际幅度；若三层同量级 ⇒ 无补偿，根因在 artifact 生成端（需找回生成该 `.ninfer` 的打包器）。
2. 在 `vision.cpp:438` 的 `ops::layer_norm(x, block.norm2.weight, block.norm2.bias, 1e-6F, h, stream);` 之后加 `NINFER_VISION_NONORM2`，用归一化增益重跑红/蓝图；若答 Red/Blue 即确认 k 是病因。

服务端（`ninfer/apps/serve_mini/main.cpp`）与文本链路不受影响；所有探针在 `NINFER_VISION_TRACE` / `NINFER_LN_TRACE` 门控下，默认静默。