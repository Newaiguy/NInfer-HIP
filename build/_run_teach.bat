@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_VERIFY_SIMT=1
set NINFER_MTP_TEACHER=1
set NINFER_MTP_DEBUG=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 32768 --max-new 6 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_teach_500.txt 2>&1
echo DONE1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 4 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_teach_5642.txt 2>&1
echo DONE2
