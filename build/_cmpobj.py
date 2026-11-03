import os
gz=r"D:\ninfer-hip-migrate\build\_gz"
cur=r"D:\ninfer-hip-migrate\build_nordc"
names=["core_tensor.cpp.obj","core_dtype.cpp.obj","artifact_schema.cpp.obj","models_qwen3_5_frontend_tokenizer.cpp.obj","models_qwen3_5_execution_ffn.cpp.obj","ops_linear_gguf_ggml_bridge.cu.o","ops_linear_gguf_ggml_vec_iq3_s.cu.o"]
for n in names:
    a=os.path.join(gz,n); b=os.path.join(cur,n)
    if not (os.path.exists(a) and os.path.exists(b)):
        print("%-56s missing (a=%s b=%s)"%(n,os.path.exists(a),os.path.exists(b))); continue
    sa,sb=os.path.getsize(a),os.path.getsize(b)
    print("%-56s old=%9d new=%9d  delta=%+d (%+.1f%%)"%(n,sa,sb,sb-sa,(sb-sa)*100.0/sa))
