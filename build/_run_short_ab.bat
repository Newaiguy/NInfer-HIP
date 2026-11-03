@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer

echo === AR t500 ===
set NINFER_MTP_DEBUG=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 8192 --max-new 6 --kv bf16 --no-graph > build\_s500_ar.txt 2>&1

echo === MTP t500 dw1 ===
set NINFER_MTP_DEBUG=1
set NINFER_MTP_TRACE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_t500.txt --ctx 8192 --max-new 6 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_s500_mtp.txt 2>&1

echo ALLDONE