@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DBGW=1
set NINFER_MTP_TRACE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 2 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 1 > build\_o_wdbg.txt 2>&1
echo DONE