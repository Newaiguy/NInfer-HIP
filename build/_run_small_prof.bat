@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
echo === 0.5K bf16 KV profile ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 3 --kv bf16 --no-graph > build\_bf16_small_prof.txt 2>&1
echo === 0.5K int4 KV profile ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 3 --kv rk4v4-e8 --no-graph > build\_i4_small_prof.txt 2>&1
set NINFER_PROFILE_PREFILL=
echo ALLDONE
