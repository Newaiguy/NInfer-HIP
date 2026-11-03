@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set A=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo === 32K int4 AR ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_p_32k_i4.txt 2>&1
echo === 128K int4 AR ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_p_128k_i4.txt 2>&1
echo ALLDONE
