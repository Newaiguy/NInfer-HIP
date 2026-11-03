@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\compile_one.py models/qwen3_5/program/planning/startup.cpp > build\_c_startup.log 2>&1
findstr /C:"rc=" build\_c_startup.log
python probe_rebuilt\swap_lib.py models/qwen3_5/program/planning/startup.cpp >> build\_c_startup.log 2>&1
echo SWAPPED
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py >> build\_c_startup.log 2>&1
echo LINKED
