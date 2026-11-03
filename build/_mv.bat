@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_MAXVEC1
set NINFER_NORDC=1
if exist build\_mv.log del build\_mv.log
copy /y build\infer_mini_nordc.exe build\_prod_backup.exe > nul
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\gguf_linear.cpp >> build\_mv.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\gguf_linear.cpp >> build\_mv.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_mv.log 2>&1"
copy /y build\infer_mini_nordc.exe build\MV.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\MV.exe --arms mtp,8k > build\_mv.out 2>&1"
echo DONE >> build\_mv.out