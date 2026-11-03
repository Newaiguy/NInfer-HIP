@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_DFLASH_DIAG=1
set NINFER_DFLASH_IDS=1
D:\anaconda3\python.exe probe_rebuilt\run_capture.py build\infer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --kv rk4v4-e8 --max-new 16 --spec dflash2 --draft-tokens 3 --no-graph > build\_dfng.txt 2>&1
echo DONE_DFNG