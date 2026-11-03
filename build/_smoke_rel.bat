@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r1
python harness\probe_rebuilt\run_capture.py bin\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks\tasks_t500.txt --ctx 4096 --max-new 12 --kv rk4v4-e8
