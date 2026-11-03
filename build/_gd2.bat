@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_GDN_DV2
set NINFER_NORDC=1
if exist build\_gd2.log del build\_gd2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear_attention\gated_delta_net\recurrent.cu >> build\_gd2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear_attention\gated_delta_net\recurrent.cu >> build\_gd2.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_gd2.log 2>&1"
copy /y build\infer_mini_nordc.exe build\GD2.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\GD2.exe --arms 8k,96k,mtp > build\_gd2gate.out 2>&1"
echo ALLDONE_GD2 >> build\_gd2.log