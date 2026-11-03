@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
echo ==== arena.cu ====
python probe_rebuilt\compile_one.py core/arena.cu
python probe_rebuilt\swap_lib.py core/arena.cu
echo ==== mini_main ====
python probe_rebuilt\compile_abs.py "D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\mini_main.cpp" mini_main.obj
set NINFER_NORDC=1
echo ==== link ====
python probe_rebuilt\link_exe.py
echo ALLDONE_B