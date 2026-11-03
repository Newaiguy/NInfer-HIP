@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
echo === profiled 64K ctx=69888 ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_64k.txt --ctx 69888 --max-new 2 --kv rk4v4-e8 --no-graph > build\_i4_64k_prof.txt 2>&1
echo === profiled 128K ctx=131072 ===
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 2 --kv rk4v4-e8 --no-graph > build\_i4_128k_prof.txt 2>&1
echo ALLDONE