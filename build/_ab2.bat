@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set OLD=D:\ninfer-hip-migrate\releases\infer-hip-0.1.0-pre-r6\bin\ninfer_mini_nordc.exe
echo ===PRE6 96K===
python probe_rebuilt\run_capture.py %OLD% %ART% --tasks tasks_fw96k.txt --ctx 98304 --max-new 16 --kv rk4v4-e8
echo ===PRE6 126K===
python probe_rebuilt\run_capture.py %OLD% %ART% --tasks tasks_true128k.txt --ctx 126464 --max-new 16 --kv rk4v4-e8
echo DONE_AB2