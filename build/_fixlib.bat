@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set AR=C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe
cd build_nordc
"%AR%" r ninfer_hip.lib ops_launcher_paged_kv_window.cu.o ops_wrapper_paged_kv_window.cpp.obj
cd ..
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo DONE_FIX