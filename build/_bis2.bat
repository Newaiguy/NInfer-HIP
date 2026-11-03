@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_NORDC=1
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\ops_linear_gguf_ggml_bridge.cu.o > build\_pb.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pb.log 2>&1"
copy /y build\infer_mini_nordc.exe build\PB.exe > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\ops_linear_gguf_ggml_bridge.cu.o >> build\_pb.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pb.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\PB.exe --arms 128k > build\_pb.out 2>&1"
echo DONE >> build\_pb.out
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\ops_softmax_attention_dense_causal_cache_causal_softmax_attention.cpp.obj > build\_pc.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pc.log 2>&1"
copy /y build\infer_mini_nordc.exe build\PC.exe > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\ops_softmax_attention_dense_causal_cache_causal_softmax_attention.cpp.obj >> build\_pc.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_pc.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\PC.exe --arms 128k > build\_pc.out 2>&1"
echo DONE >> build\_pc.out