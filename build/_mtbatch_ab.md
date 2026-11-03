# MTP verify batching A/B (clean, 2026-10-30 19:2x-19:5x)

Environment note: an earlier window (18:50-19:05) was contaminated (concurrent GPU jobs +
one leaked engine process) and produced bogus 11-17 t/s numbers. After cleanup the machine is
stable: repeated AR runs reproduce to +-0.4%.

## 48K (tasks_cp64km, prompt=48378, int4 rk4v4-e8, ctx 49152, max-new 12), sequential, no其他 GPU job

| run | exe | mode | prefill | decode |
|---|---|---|---|---|
| A1 | OLD (releases pre-r1 bin) | AR | 481.29 | 30.1292 |
| B1 | NEW | AR | 450.12 | 30.1293 |
| A2 | OLD | MTP dw2 (per-token loop) | 438.98 | 34.9638 |
| B2 | NEW | MTP dw2 **batched** | 438.93 | **35.5502** |
| B3 | NEW | MTP dw2 per-token (NINFER_MT_BATCH=0) | 439.65 | 34.9996 |
| A3 | OLD | AR (repeat) | 456.49 | 30.2383 |
| B4 | NEW | AR (repeat) | 441.01 | 30.1476 |

Conclusions:
- AR path unchanged by the patch (30.13 -> 30.13).
- per-token loop identical to the old binary (34.96 -> 35.00), i.e. the patch is neutral when disabled.
- batching alone: 35.00 -> 35.55 = **+1.6%** at 48K. Small because the int4 K/V of 48K
  (~58MB) still fits the 64MB L2, so the repeated per-token passes were already cheap.
- output IDS identical in all runs: `22 37 18 42 24 48 248046`; needle 7F3K9Q found.

## Expectation at 126K
KV for 126K is ~151MB >> L2, so per-token verify passes hit DRAM every time; batched should
save (T-1) full attention scans (~23ms each at 126K).
