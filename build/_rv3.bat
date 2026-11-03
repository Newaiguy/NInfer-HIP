@echo off
cd /d D:\ninfer-hip-migrate
cmd /c "set PYTHONIOENCODING=utf-8&& D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 > build\_rv3.txt 2>&1"