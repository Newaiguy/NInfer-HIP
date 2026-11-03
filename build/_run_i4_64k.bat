@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === int4 64K AR ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_64k.txt --ctx 69888 --max-new 16 --kv rk4v4-e8 > build\_i4_64k_u4.txt 2>&1
echo ALLDONE