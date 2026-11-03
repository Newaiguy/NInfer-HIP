import os,shutil
S=r"D:\ninfer-hip-migrate\ninfer\src"
B=r"D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r6\src\infer\src"
rels=[r"models\qwen3_5\execution\draft.cpp",r"models\qwen3_5\program\decode.cpp",
r"ops\linear\gguf\ggml_bridge.cu",r"ops\linear\gguf\ggml_bridge_vec.cuh",
r"ops\linear\q8\q8_ksplit_mma.cuh",r"ops\linear_attention\gated_delta_net\recurrent.cuh",
r"ops\linear_topk\linear_topk.cpp",r"ops\linear_topk\ternary.cu",
r"ops\softmax_attention\dense\causal_cache\prompt_bf16_wmma.cuh"]
for r in rels:
    shutil.copy2(os.path.join(B,r),os.path.join(S,r)); print("restored",r)
# collect TUs
tus=set()
for root,_,fs in os.walk(S):
    for f in fs:
        if not f.endswith((".cu",".cpp")): continue
        p=os.path.join(root,f)
        try: t=open(p,encoding="utf-8",errors="ignore").read()
        except: continue
        if "q8_ksplit_mma.cuh" in t or "recurrent.cuh" in t or "ggml_bridge_vec.cuh" in t or "prompt_bf16_wmma.cuh" in t:
            tus.add(os.path.relpath(p,S))
tus.update([r"models\qwen3_5\execution\draft.cpp",r"models\qwen3_5\program\decode.cpp",r"ops\linear\gguf\ggml_bridge.cu",r"ops\linear_topk\linear_topk.cpp",r"ops\linear_topk\ternary.cu"])
lines=["@echo off","cd /d D:\\ninfer-hip-migrate","set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF"]
for t in sorted(tus):
    lines.append("echo --- "+t)
    lines.append("python probe_rebuilt\\compile_one.py "+t)
    lines.append("python probe_rebuilt\\swap_lib.py "+t)
lines.append("set NINFER_NORDC=1")
lines.append("python probe_rebuilt\\link_exe.py")
lines.append("echo ALL_RESTORED")
open(r"D:\ninfer-hip-migrate\build\_restore6.bat","w",newline="\r\n").write("\n".join(lines))
print("TUs",len(tus))
for t in sorted(tus): print("  ",t)