# kvmem 移植实施计划（Leg B：逻辑 262144 + 常驻窗口）

日期：2026-11-05　参考树：D:\ninfer-hip-migrate\third_party\upstream-ninfer（基座 6cc1f9f + ninfer-kvmem.patch）
本文只记录**机制结论 + 改哪里 + 分阶段验收**，不含代码。结论全部来自参考树源码取证。

## 1. 机制（已取证，决定改动范围）

窗口化**不改注意力内核**。参考实现的 kernel 改动只有 prompt.cu 4 行（:334/:372 签名）与
causal_softmax_attention.cpp 48 行 dense_gqa4 路由；geometry.cuh 的 10 行是别的模型几何。

真正的机制是三层：

1. **逻辑空间压缩 + removed_tokens 位移**
   参考树 src/models/qwen3_5/program/program_impl.h:2146-2152：
   `compact_position(logical) = logical - sequence.window.removed_tokens`；
   KvmemWindowState（program_impl.h:614-658）字段 `std::vector<std::uint32_t> pages; // Compact execution slots -> original logical pages`。
   即常驻历史占据压缩槽 [0, visible_tokens)，新 token 追加在 visible_tokens 之后。
2. **frontier 只前移**
   我们树已有同一原语：src/models/qwen3_5/program/storage/kv_store.h:1479-1497
   `commit_frontier(handle, frontier)`（只能增大，否则 throw "KV committed frontier is invalid"），
   逐页 commit_coverage(columns) 发布有效 token 数。
3. **页表重写实现「压缩」，零拷贝**
   kv_store.h:1479 上方 :1440 ensure_mapped_to_tokens 里已用 `tables_->publish(row, begin, publish_scratch_, stream)` 批量写表；
   :1162-1169（fork）、:1359-1366（snapshot）已有「整行 table 重发布」先例。
   ⇒ 常驻集合 = 按时间序排列的物理页向量，重排只是**重写表项**，物理页不动。

### 因果性为什么仍然正确（关键推导）
- 选择只在**请求边界**发生：历史块被选/被淘汰后顺序保持时间序，新 token 追加在后。
- 因果 mask 只依赖「序号顺序 == 时间顺序」；K 的 RoPE 在写入时已烘焙、不重算。
- 因此前缀/中间块的缺席不影响剩余键的相对次序，mask 仍正确。

## 2. 我们的树缺什么（对照参考）

| 能力 | 参考实现 | 我们树现状 | 结论 |
|---|---|---|---|
| 逻辑/物理解耦 | 规划期分离 | 已做（commit 992919a：NINFER_RESIDENT_TOKENS） | 复用 |
| 整行页表重写 | window.pages + publish | kv_store.h:1440/1162/1359 已有 publish | 复用，需新增 API |
| 主机归档 | RawKvStore / HostKVExtentStore / spill_io | HostKVExtentStore 只有底座（storage/host_kv_store.h:52），无策略 | 需移植 |
| 准入 | plan 差分 | runtime/engine/context_cache/resource_manager.h:317/340 → planning/pressure.cpp:2580 isolated_request_feasible | 需放宽到逻辑容量 |
| 检索打分 | Mean-K + 图传播 | 无 | 需移植（page_softmax.cu 已编过） |
| CLI | --kvmem-* | 无 | 需新增 |

## 3. 分阶段（每阶段都能单独跑通并测速）

- **W1 准入解耦**：pressure.cpp:2582 与 resource_manager 的 inspect 允许 main_kv_pages 到**逻辑容量**，
  物理不足部分必须由窗口保证（否则 assert 在 append 时炸）。验收：262144 逻辑 + 131072 常驻，prompt 150K 不再被
  "request reservation exceeds Engine shared KV capacity" 拒。
- **W2 压缩重映射原语**：KVAddressSpace 新增 `remap_compact(handle, const std::vector<LogicalKVPageHandle>& order)`
  （内部 publish 整行 + commit_frontier(order.size()*kPagedKVPageSize)）。验收：纯 recency 窗口（丢最老、留最新）
  跑 150K prompt，token 串与「逻辑 128K + 截断相同前缀」逐字一致。
- **W3 主机归档**：移植 kvmem::RawKvStore/HostKVExtentStore 到本树，页级 D2H/H2D（必须避开 graph capture，
  在 chunk 边界做）。验收：同一 prompt 二次命中，prefill 时间降为 H2D 时间。
- **W4 选择器**：Mean-K（pre-RoPE K 的首写捕获 + running sum）+ 一跳图传播 alpha=0.2（相邻 0.05 / 出边 0.1 / 跨消息 0.25）；
  sink 12288 + recent 1024。验收：长文 QA 用例答案不劣于 recency-only。
- **W5 CLI + 双门**：--resident-tokens / --kvmem-budget / --kvmem-gen-reserve / --kvmem-method；
  速度门（各格不回退 >3%）+ 质量门（固定用例 token 串）。

## 4. 风险与红线
- 主机溢写通道 **不服务**请求内换入：实测 NINFER_HOST_KV_MIB=256 + resident=4096 仍被准入拒（commit a4185c7），
  所以 W3 必须走页级 D2H/H2D，而不是 context_cache 的 park/unpark。
- 任何阶段都必须保持 8K/96K/128K/MTP 四格 GATE PASS（TOL 0.03），源码随时可回退（tag 见 OPTIMIZATION-LOG.md）。
