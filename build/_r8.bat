@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_ROWS8
set NINFER_NORDC=1
if exist build\_r8.log del build\_r8.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_r8.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_r8.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_r8.log 2>&1"
copy /y build\infer_mini_nordc.exe build\R8.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\R8.exe --arms 8k,mtp > build\_r8gate.out 2>&1"
echo ALLDONE_R8 >> build\_r8.log