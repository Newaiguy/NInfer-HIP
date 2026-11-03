@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_mklib3.py > build\_mk3b.log 2>&1"
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_mk3b.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k,mtp > build\_q8b2.out 2>&1"
echo DONE >> build\_q8b2.out