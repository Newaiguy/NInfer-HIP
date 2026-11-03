@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
python probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/prompt.cu
python probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/prompt.cu
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo ALLDONE
