@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_SIMT_GROUP=0
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 > build\_G0_48.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32km.txt --ctx 40960 --max-new 12 --kv rk4v4-e8 > build\_G0_32.txt 2>&1
set NINFER_SIMT_GROUP=
set NINFER_SIMT_SPLITS=8
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 12 --kv rk4v4-e8 > build\_SP8_48.txt 2>&1
echo ALLDONE