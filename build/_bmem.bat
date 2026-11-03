@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
taskkill /f /im enginePRE.exe >nul 2>&1
python probe_rebuilt\compile_abs.py "D:\ninfer-hip-migrate\milestones\20260928_decode26_prefill431\probe\mini_main.cpp" mini_main.obj
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo BUILD_MINI_DONE
