@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_INGRESSDBG=1
del /q build\_ing30k.txt 2>nul
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_ing30k.txt 2>&1
echo rc=%ERRORLEVEL%
