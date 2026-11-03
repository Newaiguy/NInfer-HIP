@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo == 96k int4 (vectorized)
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_V_96k.txt 2>&1
echo == 48k int4
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 24 --kv rk4v4-e8 > build\_V_48k.txt 2>&1
echo ALLDONE