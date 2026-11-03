@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PREFILL_CHUNK=1024
echo === T1: 32K corpus ctx131072 chunk1024 ===
python probe_rebuilt\run_capture.py build\zz2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_fix_32k_ctx128.txt 2>&1
echo === T2: 128K corpus ctx131072 chunk1024 ===
python probe_rebuilt\run_capture.py build\zz2.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_fix_128k.txt 2>&1
echo ALLDONE
