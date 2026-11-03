@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 32768 --max-new 4 --kv bf16 > build\_smoke3.txt 2>&1
set NINFER_PROFILE_PREFILL=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_p1k.txt --ctx 32768 --max-new 1 --kv bf16 --no-graph > build\_pf3.txt 2>&1
echo DONE
