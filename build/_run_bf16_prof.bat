@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
echo === 32K bf16 KV profile ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 4 --kv bf16 --no-graph > build\_bf16_32k_prof.txt 2>&1
set NINFER_PROFILE_PREFILL=
echo ALLDONE
