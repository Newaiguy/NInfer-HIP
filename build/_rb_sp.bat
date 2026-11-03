@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /F /IM ninfer_mini_nordc.exe >nul 2>&1
D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/small_t.cu
if errorlevel 1 echo COMPILE_FAIL
D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/small_t.cu
set NINFER_NORDC=1
D:\anaconda3\python.exe probe_rebuilt\link_exe.py
echo ALLDONE