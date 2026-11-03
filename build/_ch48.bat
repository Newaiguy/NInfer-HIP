@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===48k ctx49152 auto===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8
echo ALLDONE_C48
