@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_SLICE_U4
set NINFER_NORDC=1
if exist build\_su4.log del build\_su4.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_su4.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_su4.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_su4.log 2>&1"
copy /y build\infer_mini_nordc.exe build\SU4.exe > nul
cmd /c "D:\anaconda3\python.exe build\_gate.py --exe build\SU4.exe --arms 8k,96k,mtp > build\_su4gate.out 2>&1"
echo ALLDONE_SU4 >> build\_su4.log