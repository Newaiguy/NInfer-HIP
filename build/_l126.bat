@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===LONG_128K_ctx131072_run1===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 131072 --max-new 20 --kv rk4v4-e8
echo ===LONG_128K_ctx131072_run2===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 131072 --max-new 20 --kv rk4v4-e8
echo ALLDONE_L126