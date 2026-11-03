@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DEBUG_LAYERS=1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph > build/_lay3.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph > build/_lay4.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_SIMT_DBGP=1
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe E:/ninfer-models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph > build/_simt2.txt 2>&1"
echo ABDONE
