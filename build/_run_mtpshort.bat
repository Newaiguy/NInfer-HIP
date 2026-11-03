@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
set EXE=build\zz4.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_t500.txt --ctx 4096 --max-new 12 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 3 > build\_mtp_short.txt 2>&1
echo SHORTDONE
