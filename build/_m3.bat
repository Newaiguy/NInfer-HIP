@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms mtp,mtp,mtp > build\_m3.out 2>&1"
echo DONE >> build\_m3.out