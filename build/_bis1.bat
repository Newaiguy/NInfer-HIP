@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_NORDC=1
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build\_gz\ops_softmax_attention_dense_causal_cache_prompt.cu.o > build\_b1.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_b1.log 2>&1"
copy /y build\infer_mini_nordc.exe build\POLD.exe > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\ops_softmax_attention_dense_causal_cache_prompt.cu.o >> build\_b1.log 2>&1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_b1.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\POLD.exe --arms 128k > build\_pold.out 2>&1"
echo DONE >> build\_pold.out