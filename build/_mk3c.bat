@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_mklib3.py > build\_mk3c.log 2>&1"
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_mk3c.log 2>&1"
copy /y build\infer_mini_nordc.exe build\Q8B.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\Q8B.exe --arms 8k,96k,mtp > build\_q8f.out 2>&1"
echo DONE >> build\_q8f.out