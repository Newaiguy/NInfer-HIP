@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MAX_ELEMS=200000
set NINFER_NO_MTP_PROMPT=1
set NINFER_SIMT_SPLITS=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/s1_a
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_s1_a.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/s1_b
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_s1_b.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
echo S1DONE
