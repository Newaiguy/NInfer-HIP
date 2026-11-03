@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===PF-32K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===PF-64K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 2 --kv rk4v4-e8
echo ALLDONE_PF