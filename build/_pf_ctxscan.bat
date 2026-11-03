@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_p1k.txt --ctx 8192 --max-new 1 --kv bf16 --no-graph > build\_pf_bf16_c8k.txt 2>&1
echo C8KDONE
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_p1k.txt --ctx 16384 --max-new 1 --kv bf16 --no-graph > build\_pf_bf16_c16k.txt 2>&1
echo C16KDONE
