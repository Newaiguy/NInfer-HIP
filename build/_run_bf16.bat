@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
set EXE=build\zz4.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 4 --kv bf16 --no-graph > build\_prof_bf16.txt 2>&1
echo BF16DONE
