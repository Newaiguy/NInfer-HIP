@echo off
cd /d D:\ninfer-hip-migrate
call build\_rebuild_g.bat ops\softmax_attention\dense\causal_cache\prompt.cu
echo ===REV-32K===
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===REV-8K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv rk4v4-e8
echo REVDONE