@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
set NINFER_NORDC=1
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu > build\_rs2.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_rs2.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_rs2.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k > build\_rs2gate.out 2>&1"
cmd /c "D:\anaconda3\python.exe build\_prov.py >> build\_rs2.log 2>&1"
echo ALLDONE_RS2 >> build\_rs2.log