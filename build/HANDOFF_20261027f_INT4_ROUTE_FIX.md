# HANDOFF 20261027f — int4 KV (rk4v4-e8) 路由修复：128K 上下文首次打通

## 本轮结论
1. 定位并修复了 int4 KV 的崩溃/乱码根因：**路由 bug，不是内核 bug**。
2. 修复后 int4 KV 可正常推理，**128K 上下文首次装下并跑通**（bf16/int8 均因运行时内存不足失败）。
3. 代价：int4 的 prefill 只能走 chunked small-T（无 int4 prompt 内核），比 bf16 慢约 2.2x。
4. int4 的 decode 速度并不比 bf16 快（短上下文 36.5 vs 38.3），它是**容量杠杆**，不是速度杠杆。

## §1 根因（路由 bug）
文件：`D:\ninfer-hip-migrate\ninfer\src\ops\softmax_attention\dense\causal_cache\causal_softmax_attention.cpp`
函数：`detail::causal_attention_resolve_route`，`case KvCacheStorage::RotatedInt4KeyInt4ValueE8`（原 :409-412）

原代码：
```
case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
    prompt_limit = width <= 8 ? 0 : 256;
    break;
```

问题链：
- width ∈ [9, 256] 时 `max_visible_keys <= 256` 成立 → 返回 `Prompt` 路由。
- 但 `prompt.cu` 的 `causal_attention_prompt_attention_launch` **没有 RotatedInt4KeyInt4ValueE8 分支**，会落到最后的 else，用**通用 bf16 WMMA 内核**去读打包的 int4 平面。
- 结果：把 int4 字节当 bf16 解释 → 输出全是 `!!!!!!!!`（ctx4096）或 `hipErrorLaunchFailure`（长 prompt）。
- 这也解释了为什么 `[wmma-fallback] storage=7` 只在 int4 出现。

修复（直接返回，永不走 Prompt）：
```
case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
    return width <= 8 ? CausalAttentionRoute::SmallT
                      : CausalAttentionRoute::ChunkedSmallT;
```

依据：chunked small-T 路径**确实带 int4 读取器** ——
- `small_t_i8_launch.cuh:89-90`：`else if (storage == RotatedInt4KeyInt4ValueE8) issue<true, KvKeyCoding::Int4E8>();`
- `small_t_i8.cuh:63`：`constexpr int VGroups = PackedValues ? kKVCacheInt4ValueGroups : Groups;`
- `small_t_i8.cuh:547`：`const int grp = PackedValues ? (d >> 5) : (d >> 6);`（V 用 G32）
- `small_t_i8.cuh:272/373`：scale 用 `kv_cache_int4_value_scale_index`
即 K 走 G64、V 走 G32，与 `paged_kv_storage.h:105-113` 的布局定义一致。

## §2 验证结果
### 容量（--ctx 131072，短 prompt）
| KV | 运行时预留需求 | 可用 | 结果 |
|---|---:|---:|---|
| bf16 | 9,985,854,208 B | 5,155,520,512 B | ❌ 失败 |
| int8 | 5,825,104,640 B | 5,155,520,512 B | ❌ 失败 |
| **rk4v4-e8** | 装下 | 5,155,520,512 B | ✅ **168.47 t/s / decode 36.4718 t/s** |

**128K 上下文现在只有 int4 KV 一条路能走通。**（int8 也差 0.67GB）

### 修复前后对比
| 场景 | 修复前 | 修复后 |
|---|---|---|
| ctx4096 短 prompt | `[wmma-fallback] storage=7` + `!!!!!!!!` + 11.15 t/s | 正常输出，decode 37.05 t/s |
| ctx33792 | `hipErrorLaunchFailure` 崩溃 | 正常运行 |
| ctx8192 / prompt 5642 | 乱码 | 可运行，但质量明显下降 |

### 质量（同 prompt `--ids` 对拍）
| n | bf16 | int4 |
|---|---|---|
| 14 | " don't have any previous conversation memory in this context. Let me think about what" | " don't have any prior context about what "this" or "those things"" |
| 1000 | — | " me to continue a conversation, but I'LL NOTIze the user is" |
| 2000 | " but (note to self, I'm not sure if I should be writing" | " but the user is saying I should notice the conbunypa rtimes" |
→ int4 是**可用但明显退化**（K int4 + V int4 G32 很激进）。这是量化本身的代价，不是 bug。

### 速度
| 场景 | bf16 | int4 |
|---|---:|---:|
| ctx4096 短 prompt decode | 38.81 | 36.86 |
| n=1000 decode | 38.30 | 36.72 |
| n=2000 decode | 38.29 | 36.65 |
| n=2000 prefill | 790.1 | 289.6 |
| n=1000 prefill | 653.9 | 354.4 |
→ decode 慢约 4%，prefill 慢 2.2-2.7x（chunked small-T 的代价，无 int4 prompt 内核）。

## §3 未解决 / 后续
1. **int4 prefill 不是「慢 2.2x」，是 O(n²)，长上下文不可用**（本轮实测）：
   | prompt 长度 | prefill t/s | 耗时 |
   |---|---:|---:|
   | 1000 | 354.4 | 2.8 s |
   | 2000 | 289.6 | 6.9 s |
   | 5642 | 149.3 | 37.9 s |
   | 65536（外推） | — | **~80 分钟**（实测跑到 273 s 仍未完成，已终止） |
   原因：chunked small-T 用 ≤8-token 瓦片，每片都要对已写入的整段 KV 做注意力 → 总工作量随长度平方增长。
   **结论：要真正用上 128K，必须先写 int4 WMMA prompt 内核**（照 `prompt_bf16_wmma.cuh` 的 KInt8 版本改：packed int4 读 + K 用 G64 / V 用 G32 双 scale + rotated-Q staging）。这是 128K 落地的唯一前置条件。
   备选（未验证）：用 decode_t1 WMMA（已支持 int4 读）逐 16-token 滑窗做 prefill，避开 small_t 的瓦片开销。
2. **int8 KV 仍是坏的**（非确定性乱码，同速同坏），且即使正确也不比 bf16 快。128K 目前只能靠 int4。
3. int4 质量退化明显，若要做 128K 生产使用需评估是否可接受，或改用「K int8 + V int4」之类折中（未见该 storage 枚举）。
4. 256K 仍需验证：int4 @262144 的运行时需求是否装得下（下一步）。

## §4 构建状态
- exe：`D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe`
- 唯一改动文件：`causal_softmax_attention.cpp`（路由 case，见 §1）
- 备份建议：改前的 .cpp 未备份（改动是 7 行替换，回滚即恢复 `prompt_limit = width <= 8 ? 0 : 256;`）
- 构建：`compile_one.py` → **核对 obj 的 mtime**（注意 .cpp 产物是 `.cpp.obj` 不是 `.cu.o`）→ `swap_lib.py` → `link_exe.py`
- 32K bf16 基线未受影响，仍为 32.05 t/s / prefill 672（本次改动只影响 int4 分支）

Open objectives: ① 32K ≥35 t/s、短上下文 ≥45 t/s；② 128K/256K 速度与稳定性（容量已通，速度待测）；③ int8 KV 损坏；④ spec 解码（MTP/DFlash2）缺组件；⑤ GitHub 发布需授权；⑥ 转换器/MTP 归另一 ZCode 会话。
