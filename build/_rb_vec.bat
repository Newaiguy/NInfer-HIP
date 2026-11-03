@echo off
cd /d D:\ninfer-hip-migrate
taskkill /F /IM ninfer_mini_nordc.exe >nul 2>&1
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
python probe_rebuilt\compile_one.py ops/linear/gguf/ggml_vec_iq3_s.cu
python probe_rebuilt\swap_lib.py ops/linear/gguf/ggml_vec_iq3_s.cu
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo ALLDONE