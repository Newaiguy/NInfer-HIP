@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 128K int4 AR unroll2 ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_i4_128k_u4.txt 2>&1
echo ALLDONE