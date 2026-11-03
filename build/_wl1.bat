@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 8192 --max-new 12 --kv bf16 > build\_WL_4ke.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv bf16 > build\_WL_8km.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp16km.txt --ctx 20480 --max-new 12 --kv bf16 > build\_WL_16km.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp23km.txt --ctx 32768 --max-new 12 --kv bf16 > build\_WL_23km.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv bf16 > build\_WL_32kb.txt 2>&1
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp32km.txt --ctx 40960 --max-new 12 --kv rk4v4-e8 > build\_WL_32ki4.txt 2>&1
echo ALLDONE