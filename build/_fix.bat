@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py models\qwen3_5\execution\text.cpp > build\_fix.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_fix.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k > build\_fix8.out 2>&1"
echo DONE >> build\_fix8.out