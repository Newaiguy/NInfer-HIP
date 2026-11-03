@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=3
set NINFER_NO_MTP_PROMPT=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/dq_a
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_dq_a.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/dq_b
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_dq_b.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
echo DQDONE
