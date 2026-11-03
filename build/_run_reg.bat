@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
copy /Y build\ninfer_mini_nordc.exe build\zz4.exe >nul
python probe_rebuilt\run_capture.py build\zz4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_reg_32k_ctx128.txt 2>&1
python probe_rebuilt\run_capture.py build\zz4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_reg_32k.txt 2>&1
echo ALLDONE
