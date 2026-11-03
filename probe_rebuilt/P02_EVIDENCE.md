# P0-2 int8 长上下文坍缩 — 证据全景与收敛分析（2026-10-08）

## 现象
int8 KV @95232 生成 "!!!!!!!"（token 0 × N）；bf16 @95232 正常英文。阈值 ~92k-95k。

## 三天假设演进（每轮跑测推翻一轮，致歉）
1. ❌ int8 KV cache 页/索引越界 → 静态排查：偏移全 int64、布局一致，排除
2. ❌ attention 内核 NaN（QK/P/PV/OUT 探针）→ 探针全 0，排除
3. ❌ layer 58 MLP NaN（tag=580）→ **hipMemcpyFromSymbol 传数组指针的 bug 误报**（读回 0x7FC00000）
4. ❌ ffn activation/residual NaN → per-tag 正确探针全程无触发
5. ❌ "有限但数值退化" → logits dump 实锤 **final_hidden/logits 是真 NaN**（不是退化）
6. ✅ **当前事实（lg5 单次跑测内，全部同步可信）**：
   - 64 层每层 mixer/mlp 后的 x：**nan=0**（同步计数，128 行打印）
   - final rmsnorm 输出（last_xf）：**5120 全 NaN**
   - lm_head 输出（logits）：**248077 全 NaN**（= last_xf 全 NaN 的必然结果，lm_head 内核被 bf16 对照证明无问题）
   - rmsnorm 事后读的输入 x：全 NaN（但可能是被 rmsnorm 输出覆盖后的值）

## 唯一矛盾点（lg6 在验证）
逐层计数（rmsnorm 前）说 x 干净；rmsnorm 输出全 NaN。两读之间只有一次 rmsnorm。
- 若 lg6 的 **rmsnorm 前输入干净** → rmsnorm 内核在该状态下产出 NaN（下一步：读内核找 bug，不再跑测）
- 若 lg6 的 **rmsnorm 前输入已 NaN** → 计数与 dump 读的内存不一致（探针 bug，坍缩另有原因）

## ⚠️ 重大怀疑（2026-10-08 晚）：所有计数可能是"假 0"
**ninfer_nan_count 的 hipMalloc/hipMemset/launch/hipMemcpy 全部没检查返回值**。若 int8 路径某处发生**非法内存访问**（OOB），HIP 上下文毒化后：
- 所有后续 API 静默失败 → 计数恒 0（假 0）
- dump 的 hipMemcpy 读到 poison 内存 → 全 NaN（假 NaN，整齐 0x7FFF 位模式）
- 驱动累积错误 → 11-13 分钟 TDR 黑屏（规律性！）
- bf16 不触发 OOB → 全部正常

**统一解释**：NaN 是症状不是病因；真凶 = int8 路径某处非法访问。
**当前跑测（hip_95k）**：计数带完整错误检查，负返回值 = HIP 错误码 → 直接暴露非法访问的层位。

## 已验证为正常/无关的部件
lm_head 内核（bf16 对照）、append 写路径（每 token 每 group 写全）、K 旋转自洽（append/Q/decode 三处配对）、页表偏移（int64）、scale 索引（decode/prompt 一致）、rmsnorm 数学（fp32 累加+rsqrtf，有限输入不可能出 NaN —— 除非输入含 Inf，Inf×0=NaN）

## 黑屏教训（与本 bug 无关但重要）
printf 洪水 → TDR；hipMemcpyFromSymbol 数组指针 → 假数据；长跑轮间需冷却。
