@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\MT1.exe --arms 8k,8k,mtp > build\_mt2.out 2>&1"
echo DONE >> build\_mt2.out