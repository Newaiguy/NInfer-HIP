@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PREFILL_CHUNK=1024
python probe_rebuilt\run_capture.py build\zz3.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ks_32k_ctx128.txt 2>&1
echo DONE1
python probe_rebuilt\run_capture.py build\zz3.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_ks_128k.txt 2>&1
echo DONE2
