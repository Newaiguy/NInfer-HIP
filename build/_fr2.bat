@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "D:\anaconda3\python.exe probe_rebuilt\full_rebuild.py > build\_fr2.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_mklib3.py > build\_mk3d.log 2>&1"
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_mk3d.log 2>&1"
copy /y build\infer_mini_nordc.exe build\BASE2.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\BASE2.exe --arms 8k,96k,mtp > build\_base2.out 2>&1"
echo ALLDONE >> build\_base2.out