@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_IQ3_NOALU
set NINFER_NORDC=1
if exist build\_q3a.log del build\_q3a.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_q3a.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_q3a.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_q3a.log 2>&1"
copy /y build\infer_mini_nordc.exe build\Q3ALU.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\Q3ALU.exe --arms 8k,mtp > build\_q3agate.out 2>&1"
echo ALLDONE_Q3A >> build\_q3a.log