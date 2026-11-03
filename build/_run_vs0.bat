@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_NO_MTP_PROMPT=1
set NINFER_VERIFY_SIMT=0
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set ARGS=--tasks tasks_t500.txt --ctx 4096 --max-new 2 --kv rk4v4-e8 --no-graph
set RUN=python probe_rebuilt/run_capture.py build/ninfer_mini_nordc.exe %MOD%
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_vs0_1.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_vs0_2.txt 2>&1"
taskkill /f /im ninfer_mini_nordc.exe >nul 2>&1
cmd /c "%RUN% %ARGS% > build/_vs0_3.txt 2>&1"
echo VSDONE
