# HANDOFF 20261028c —— MTP 解锁：官方 v3 artifact 下载（收尾）

日期：2026-10-28 夜（goal round 13-14 之间，用户指示"下载完今天就收尾，明天继续"）

## 今日核心结论（已向用户确认）
1. **官方没有"不带 mtp 的 v3"**——官方 `WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3` 一个文件内
   自带 `text + vision + mtp + dflash2` 四个组件（还有 proposal head）。用户此前记的"v3 不带 mtp"是
   误解（本地自转版才是不带 mtp 的，因为它转换时 gguf 源非 -mtp + components 只含 text）。
2. **不用本地重转**：官方 v3 直接下载即得 MTP（还有 DFlash2/Vision 可选项），省去 --device cpu 重转
   12GB+ 的风险；且官方 benchmark（MTP 3 drafts：3090 108.7 t/s）就是跑的这个文件。
3. **显存账（回答"15GB 是不是只能走 kvmem"）**：磁盘 15GB ≠ 显存占用。按 binding 前缀拆分：
   - text 权重 = **11.755 GB**（与自转版 10.96GB 同源同 recipe，一致）
   - mtp = 0.348 GB、dflash2 = 2.227 GB、proposal = 0.378 GB、vision = 0.296 GB
   - dflash2/proposal/vision **不进显存**（组件 lazy 按需加载，config.cpp:322-337）
   - **32K + MTP + int8 KV ≈ 13.4GB < 15.92GB → 装得下，32K 不需要 kvmem**
   - **128K + MTP + int8 KV ≈ 16.5GB > 15.92GB → 128K 必须 int4 KV（16.2GB 仍超 0.3GB）
     或 kvmem offload（m03323 方向），这正是用户担心的场景**

## 官方 v3 artifact 关键事实（已核）
- HF repo：WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3
- 文件：`Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer`，**15,017,456,896 B = 13.98 GiB**
- manifest（已解析，_dump_v3comps.py / _dump_v3percomp.py）：
  - components = {text: Qwen3_5ForCausalLM, vision, mtp: **Qwen3_5MTP**, dflash2: DFlash2DraftModel}
  - objects 1249（1242 tensor + 1 resource 12.8MB tokenizer + aux）
  - 格式分布：gguf_iq3_s 3.64GB / gguf_iq4_xs 3.02 / gguf_iq3_xxs 2.08 / gguf_q4_k 1.96 / q8_g32_fp16 1.89（dflash2）/ gguf_iq2_s 0.80 / bf16 0.45（vision 等）/ gguf_q6_k 0.35（MTP eh_proj）/ gguf_q2_k 0.24 / gguf_iq2_xs 0.22 / q4_g64 0.13 / q5_g64 0.11 / gguf_iq2_xxs 0.10 / gguf_iq1_m 0.02
- text bindings 963、mtp 16、vision 441、dflash2 91
- **mtp 架构 = Qwen3_5MTP，与引擎 config.cpp:327-330 要求的架构完全匹配**
- 官方 serve 命令（README）：`--max-context 176128 --kv-capacity 176128 --kv-dtype rk8v4 --gdn-state-fp16 --spec mtp --draft-tokens 3`（24GB 卡）；也支持 `--spec dflash2 --draft-tokens 5`

## 引擎侧兼容性（已核，无需改动）
- 格式注册表完整：16 个 gguf_ 块格式全部登记（formats.cpp:26-40），与自转版同源可读
- 容器 magic：kEntryMagic = "NINFER\0\3"（framing.h:9-12），官方 v3 正是此版本
- MTP 执行路径完整存在且已编译：program/decode.cpp:840、graphs.cpp:151/338/426、prefill.cpp:526-941、
  execution/mtp.cpp（mtp_projection/kv/query_gate + mtp_pack.h）
- mini_main CLI：--spec mtp --draft-tokens N [--lm-head-draft] 全支持，--kv 支持 bf16/int8/fp8/nvfp4/k8v4/rk4v4-e8/q4_0

## 下载（进行中/完成）
- 源：hf-mirror.com 直连（不走代理，符合模型大文件规范）；E 盘 30.4GB 空间够
- 第一版单线程 job 被 Start-Job 会话退出杀死（卡 1MB）→ 换 harness 后台 job 续传（pwsh-556，约 7-8MB/s 单线）
- 用户问能否加速 → 本机无 aria2/IDM/迅雷 → 改写 **4 段并发 Range 下载**（job pwsh-577，_dl4b.py）：
  保留已下 7,796,162,560 B 为 base，4 连接各 1,805,323,584 B，完成后 seek 合并回 final；优先校验
  final size == 15017456896，再跑 _check_mtp.py / _dump_v3comps.py 确认 manifest 完整。

## 明天第一步（下载完成后）
1. 确认文件 size == 15017456896 B && _check_mtp.py 输出 "MTP COMPONENT PRESENT: OK"
2. 短上下文 MTP 冒烟：`python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe
   E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt
   --ctx 8192 --max-new 32 --kv int8 --spec mtp --draft-tokens 3 --temp 0`（注意 PYTHONIOENCODING=utf-8，
   日志用 cmd /c ... > file 2>&1，_show.py 读）
3. 验证输出通顺 + token id 确定性（bf16 KV 位级确定、打包 KV 非确定已知）
4. 32K MTP 测速（tasks_long.txt, --ctx 32768, --kv int8/int4, --spec mtp --draft-tokens 3）
   目标：相对无推测 32.3 t/s 的加速比（官方 N 卡 1.81x @MTP3，预期 9070XT 32K ~55 t/s 不可达但应显著超 35）
5. 128K：先试 int4 KV + MTP；若超显存转 kvmem offload（m03323 方向）或 int4 KV 精简

## 基建状态（未变，回归用）
- 最优正确配置：bf16 KV + SIMT attention + graph on：ctx512 36.4-36.9 / 8K 36.6-36.7 / 32K 32.0-32.3 t/s（prefill 672-674）
- 32K ids 基线：`332 11635 391 4222 11 279 1156 369 9859 364 264 11782 314 279 3766 1414 13 561 1558 1220`
- 当前 exe：build/ninfer_mini_nordc.exe 193,557,504 B / 2026-10-27 21:25:29（含 NINFER_PREFILL_CHUNK env 支持）
- 自转版（无 MTP）：E:\ninfer-models\qwen3_8_27b_gsq_iq3s.ninfer 11,768,387,328 B
## 2026-10-27 23:25 最终验证 (完成 OK)
- final size == 15017456896 B, 与 hf-mirror HEAD 预期一致
- _check_mtp.py: components=[text,vision,mtp,dflash2], objects=1249, MTP COMPONENT PRESENT: OK
- _dump_v3percomp.py: text 11.755GB(829) / dflash2 2.227GB(66) / proposal 0.378GB(2) / mtp 0.348GB(12) / vision 0.296GB(333)
- 4段并发合并成功, seg 文件已删除, E盘剩 16.5GB
- 明天直接从 [短上下文 MTP 冒烟] 开始 (见本文档命令)
