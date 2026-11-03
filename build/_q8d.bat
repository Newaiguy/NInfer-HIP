@echo off
cd /d D:\ninfer-hip-migrate
copy /y build_nordc\ninfer_hip.lib.goldbak build_nordc\ninfer_hip.lib > nul
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py > build\_q8d.log 2>&1"
echo DONE >> build\_q8d.log