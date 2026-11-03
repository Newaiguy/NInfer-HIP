@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_SIMT_GROUP=0
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 12 --kv bf16 > build\_G0_32b.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 > build\_G0_96.txt 2>&1
set NINFER_SIMT_GROUP=
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 12 --kv bf16 > build\_G6_32b.txt 2>&1
echo ALLDONE