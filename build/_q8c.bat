@echo off
cd /d D:\ninfer-hip-migrate
copy /y build_nordc\ninfer_hip.lib.goldbak build_nordc\ninfer_hip.lib > nul
"C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe" r build_nordc\ninfer_hip.lib build_nordc\ops_linear_gguf_ggml_vec_iq3_s.cu.o
copy /y build\infer_mini_nordc.exe build\_q8b_pre.exe > nul
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py > build\_q8c.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k,mtp > build\_q8c.out 2>&1"
echo DONE >> build\_q8c.out