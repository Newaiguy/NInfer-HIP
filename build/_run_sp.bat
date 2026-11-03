@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_NO_MTP_PROMPT=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 2 --kv rk4v4-e8 --no-graph
set RUN=python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD%

taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_SIMT_SPLITS=1
cmd /c "%RUN% %ARGS% > build/_sp1_a.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_sp1_b.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_sp1_c.txt 2>&1"

taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
set NINFER_SIMT_SPLITS=4
cmd /c "%RUN% %ARGS% > build/_sp4_a.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_sp4_b.txt 2>&1"
echo SPDONE
