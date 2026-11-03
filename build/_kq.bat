@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py D:\ninfer-hip-migrate\build\engineA.exe %ART% --tasks tasks_kq4.txt --ctx 4096 --max-new 200 --kv bf16 > D:\ninfer-hip-migrate\build\_KQ_tasks.txt 2>&1
echo ALLDONE