@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
taskkill /f /im ninfer_mini_nordc.exe > nul 2>&1
set NINFER_NORDC=1
python probe_rebuilt\link_exe.py
if errorlevel 1 ( echo LINKFAIL & exit /b 1 )
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 3 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_simtdbg.txt 2>&1
echo ALLDONE
