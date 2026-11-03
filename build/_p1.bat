@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo == 32k int4 ctx32768
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32km.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 > build\_P_32k.txt 2>&1
echo == 48k int4 no-graph
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 8 --kv rk4v4-e8 --no-graph > build\_P_48k.txt 2>&1
echo ALLDONE