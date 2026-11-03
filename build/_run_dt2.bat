@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MAX_ELEMS=200000
set NINFER_NO_MTP_PROMPT=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 1 --kv rk4v4-e8 --no-graph
if "%1"=="ser" set AMD_SERIALIZE_KERNEL=3
if "%1"=="ser" set AMD_SERIALIZE_COPY=3
if "%1"=="blk" set HIP_LAUNCH_BLOCKING=1
set TAG=%1
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/de_%TAG%_a
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_de_%TAG%_a.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_DUMP_LAYERS=build/de_%TAG%_b
cmd /c "python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD% %ARGS% > build/_de_%TAG%_b.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
echo DONE_%TAG%
