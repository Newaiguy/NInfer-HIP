@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
set EXE=build\infer_mini_nordc.exe
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===AB-PROJ-SKIP===
set NINFER_SKIP_GDNPROJ=1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
set NINFER_SKIP_GDNPROJ=
echo ===AB-GDN-SKIP===
set NINFER_SKIP_GDN=1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ABDONE