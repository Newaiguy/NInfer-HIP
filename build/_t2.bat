@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_T2ROWS2
set NINFER_NORDC=1
if exist build\_t2.log del build\_t2.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_t2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_t2.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_t2.log 2>&1"
copy /y build\infer_mini_nordc.exe build\T2.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\T2.exe --arms mtp,8k > build\_t2gate.out 2>&1"
echo ALLDONE_T2 >> build\_t2.log