@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\compile_one.py ops/softmax_attention/dense/causal_cache/prompt.cu
python probe_rebuilt\swap_lib.py ops/softmax_attention/dense/causal_cache/prompt.cu
powershell -NoProfile -Command "Get-Process ninfer_mini_nordc -EA SilentlyContinue | Stop-Process -Force"
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo BUILDDONE
