@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo ===MOLD===
python probe_rebuilt\run_capture.py build\old6.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3k.txt --ctx 98304 --max-new 4 --kv rk4v4-e8
echo ===MNEW===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3k.txt --ctx 98304 --max-new 4 --kv rk4v4-e8
echo DONE_MEM