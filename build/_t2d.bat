@echo off
cd /d D:\ninfer-hip-migrate
set NINFER_EXTRA_DEFS=-DNINFER_VEC_DEBUG_OFF
set NINFER_NORDC=1
if exist build\_t2d.log del build\_t2d.log
cmd /c "D:\anaconda3\python.exe probe_rebuilt\compile_one.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_t2d.log 2>&1"
cmd /c "D:\anaconda3\python.exe probe_rebuilt\swap_lib.py ops\linear\gguf\ggml_vec_iq3_s.cu >> build\_t2d.log 2>&1"
set NINFER_EXTRA_DEFS=
cmd /c "D:\anaconda3\python.exe probe_rebuilt\link_exe.py >> build\_t2d.log 2>&1"
cmd /c "D:\anaconda3\python.exe build\_gate.py --arms 8k,96k,mtp > build\_t2dgate.out 2>&1"
cmd /c "D:\anaconda3\python.exe build\_prov.py >> build\_t2d.log 2>&1"
echo ALLDONE_T2D >> build\_t2d.log