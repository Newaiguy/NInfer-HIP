@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\H10.exe --arms 96k > build\_h10_96.out 2>&1"
echo DONE >> build\_h10_96.out
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\H10.exe --arms 128k > build\_h10_128.out 2>&1"
echo DONE >> build\_h10_128.out