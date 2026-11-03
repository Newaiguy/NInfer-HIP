@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_zh_small.txt --ctx 2048 --max-new 64 --kv rk4v4-e8 > build\_zh_out2.txt 2>&1
echo DONE
