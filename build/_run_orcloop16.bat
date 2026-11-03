@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=64
set NINFER_MTP_COL_BACK=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 8192 --max-new 1 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 16 > build\_orcloop16.txt 2>&1
echo RC=%ERRORLEVEL%
