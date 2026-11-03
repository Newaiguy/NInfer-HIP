@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\attn_input_proj\q8\q8_dflash2_attn_input.cu
set NINFER_NORDC=1
D:\anaconda3\python.exe probe_rebuilt\link_exe.py
echo KB2_DONE