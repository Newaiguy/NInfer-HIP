@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
python probe_rebuilt\compile_one.py %1
python probe_rebuilt\swap_lib.py %1
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo ALLDONE_G
