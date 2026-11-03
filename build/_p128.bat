@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\old6.exe --arms 128k > build\_p128_old.out 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\infer_mini_nordc.exe --arms 128k > build\_p128_new.out 2>&1"
echo DONE >> build\_p128_old.out