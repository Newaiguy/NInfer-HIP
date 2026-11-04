## exp-W (2026-11-04 22:xx) -- KInt4 prefill: the per-ki CTA barrier is the cost; regwarp numerics still open

Goal: close the 96K prefill gap (ours 372 t/s vs pre-r6 420).

Findings (32K prompt, tasks_a32k.txt --ctx 65536 --max-new 1, one run each):
  pre-r6 reference     741.6 t/s
  baseline (staged kt)  706.6-741.6  (8k prefill 941.1 vs pre-r6 945.2 -> parity)
  regwarp, barrier OFF 759.1 t/s  (+7.4% vs baseline) BUT WRONG: gate 8k WRONG-IDS, mtp 0.00
  regwarp, barrier ON  520.8 t/s  (-27%) -- correct (gate 8k PASS 35.42 / prefill 925.9)

Conclusion: the int4 K path's cost is dominated by the per-ki __syncthreads (one per k-slice),
not by the smem round trip and not by the 4x scattered 4B code / 2B scale loads. Removing the
barrier is worth ~+7% prefill at 32K (grows with N), but the barrier-free variant is numerically
wrong, so the barrier still orders something we have not identified yet.

Checked: kt (kCausalPromptWmmaKtBytes) is referenced ONLY by the K path
  decl :126, smem layout :130/:341 (kt = q_scale + Br*kKVCacheInt8Groups), fill :492, read :663
so the barrier is not protecting Vt/Ps directly. Other barriers in the tile: :443 (Q staged),
:451 (prev tile Vt/Ps consumers done), :455 (Vt staged), :494 (K kt fill), :763 (Ps complete
before PV), :787 (Vt/Ps readers done before next tile).
Hypotheses for the regwarp breakage, in order: (a) the barrier-free loop lets a fast warp start the
next ki's global loads / next tile's staging while a slow warp is still in the P loop, and Ps
(:763) is only one barrier; (b) register pressure: the barrier-ON variant's 520.8 t/s smells like
local-memory spill from the unsigned bits[8]/float v[8] arrays.

State: source reverted to f7502b9 (known good). exe 190,555,648 B. gate 8k PASS 35.51 / 941.1.
Variant file kept at D:\ninfer-src-snapshots\_prompt_regwarp.cuh.

Next: measure the regwarp variant's VGPR/local-memory with llvm-objdump -t before any more code
changes; if it spills, rewrite the dequant without arrays (scalar u32 packing) and re-test the
barrier-ON cost -- if it drops below the staged path, the barrier was never the cost.
