@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===T1 ctx126464===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 126464 --max-new 16 --kv rk4v4-e8
echo ===T2 ctx131072===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8
echo DONE_T12