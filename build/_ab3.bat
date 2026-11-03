@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
copy /y "D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r6\bin\ninfer_mini_nordc.exe" build\old6.exe > nul
if not exist build\old6.exe (echo COPY_FAIL & exit /b 1)
echo ===OLD 96K===
python probe_rebuilt\run_capture.py build\old6.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===OLD 126K===
python probe_rebuilt\run_capture.py build\old6.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128k.txt --ctx 126464 --max-new 16 --kv rk4v4-e8
echo DONE_AB3