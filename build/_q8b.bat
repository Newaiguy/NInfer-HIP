@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF -DNINFER_Q8B
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu > build\_q8b.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_q8b.log 2>&1"
copy /y build\infer_mini_nordc.exe build\_q8b_bak.exe > nul
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_q8b.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k mtp > build\_q8b.out 2>&1"
echo DONE >> build\_q8b.out