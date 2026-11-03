@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PREFILL_CHUNK=1024
echo === 32K int4 chunk1024 repeat ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_i4_32k_u4_c1024_repeat.txt 2>&1
echo ALLDONE