@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTDBG=1
set NINFER_NO_MTP_PROMPT=1
set NINFER_DEBUG_LAYERS=1
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %MOD% --tasks tasks_t500.txt --ctx 4096 --max-new 2 --kv rk4v4-e8 --no-graph > build\_mt1.txt 2>&1
echo MTDONE
