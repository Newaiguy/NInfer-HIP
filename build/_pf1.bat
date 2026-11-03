@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_PROFILE_DECODE=1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 8 --kv rk4v4-e8 --no-graph > build\_PF_48.txt 2>&1
set NINFER_PROFILE_DECODE=
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32km.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --no-graph > build\_NG_32.txt 2>&1
echo ALLDONE