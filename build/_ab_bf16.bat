@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 16 --kv bf16 > build\_ab_q_bf16.txt 2>&1
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 16 --kv rk4v4-e8 > build\_ab_q_i4.txt 2>&1
echo ALLDONE