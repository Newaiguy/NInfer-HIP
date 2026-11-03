@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
set EXE=build\zz4.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 4 --kv rk4v4-e8 --no-graph > build\_prof_a32.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 131072 --max-new 4 --kv rk4v4-e8 --no-graph > build\_prof_b128.txt 2>&1
echo PROFDONE
