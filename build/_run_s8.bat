@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_INT4_PROMPT_WMMA=1
echo === t500 int4 s8 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 32768 --max-new 12 --kv rk4v4-e8 > build\_s8_500.txt 2>&1
echo === 32K int4 s8 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_s8_32k.txt 2>&1
echo === 64K int4 s8 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_64k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_s8_64k.txt 2>&1
echo ALLDONE
