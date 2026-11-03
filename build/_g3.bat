@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
D:\anaconda3\python.exe probe_rebuilt\full_rebuild.py > build\_full3.log 2>&1
echo FULL_RC=%ERRORLEVEL%
set AR=C:\Program Files\AMD\ROCm\7.2\bin\llvm-ar.exe
cd build_nordc
"%AR%" r ninfer_hip.lib ops_launcher_paged_kv_window.cu.o ops_wrapper_paged_kv_window.cpp.obj
cd ..
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
echo LINK_RC=%ERRORLEVEL%
copy /y build\infer_mini_nordc.exe build\golden2.exe > nul
set PYTHONIOENCODING=utf-8
echo ===G2 8K===
python probe_rebuilt\run_capture.py build\golden2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===G2 32K===
python probe_rebuilt\run_capture.py build\golden2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 12 --kv rk4v4-e8
echo ===G2 96K===
python probe_rebuilt\run_capture.py build\golden2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===G2 126K===
python probe_rebuilt\run_capture.py build\golden2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8
echo ===G2 MTP dw2===
python probe_rebuilt\run_capture.py build\golden2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo DONE_G2