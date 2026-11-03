import os,shutil
S=r"D:\ninfer-hip-migrate\ninfer\src"
B=r"D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r6\src\infer\src"
rels=["models\\qwen3_5\\execution\\draft.cpp","models\\qwen3_5\\program\\decode.cpp","ops\\linear\\gguf\\ggml_bridge.cu","ops\\linear\\gguf\\ggml_bridge_vec.cuh","ops\\linear\\q8\\q8_ksplit_mma.cuh","ops\\linear_attention\\gated_delta_net\\recurrent.cuh","ops\\linear_topk\\linear_topk.cpp","ops\\linear_topk\\ternary.cu","ops\\softmax_attention\\dense\\causal_cache\\prompt_bf16_wmma.cuh"]
for r in rels:
    a=os.path.join(S,r); b=os.path.join(B,r)
    assert os.path.exists(b), "missing "+b
    shutil.copy2(b,a)
    print("RESTORED", r, os.path.getsize(a))