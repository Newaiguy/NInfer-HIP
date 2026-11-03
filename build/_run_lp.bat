@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_LOGIT_PROBE=1
set EXE=build\zz4.exe
set MOD=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8 --no-graph > build\_lp_ar.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %MOD% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 1 > build\_lp_mtp.txt 2>&1
echo LPDONE
