@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
python probe_rebuilt\run_capture.py build\infer_u4.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 131072 --max-new 2 --kv rk4v4-e8 --no-graph > build\_i4_32k_bigctx_prof.txt 2>&1
echo ALLDONE