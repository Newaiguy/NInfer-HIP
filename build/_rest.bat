@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_NORDC=1
copy /y build_nordc\ninfer_hip.lib.g5 build_nordc\ninfer_hip.lib > nul
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu > build\_rest.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_rest.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_rest.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k > build\_rest8.out 2>&1"
echo DONE >> build\_rest8.out