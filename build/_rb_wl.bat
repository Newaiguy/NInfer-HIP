@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /F /IM ninfer_mini_nordc.exe >nul 2>&1
taskkill /F /IM engineA.exe >nul 2>&1
timeout /t 2 >nul
set SRC=ops/softmax_attention/dense/causal_cache/decode_t1_wmma_launch.cu
D:\anaconda3\python.exe probe_rebuilt\compile_one.py %SRC%
D:\anaconda3\python.exe probe_rebuilt\swap_lib.py %SRC%
echo LINK
set NINFER_NORDC=1
D:\anaconda3\python.exe probe_rebuilt\link_exe.py
echo ALLDONE