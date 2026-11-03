@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
echo == cp4ke smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 4096 --max-new 10 --kv bf16 > build\_ST_cp4ke.txt 2>&1
echo == cp8km smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_ST_cp8km.txt 2>&1
echo == cp8ke smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8ke.txt --ctx 16384 --max-new 10 --kv bf16 > build\_ST_cp8ke.txt 2>&1
echo == cp16km smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_ST_cp16km.txt 2>&1
echo == cp16ke smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp16ke.txt --ctx 24576 --max-new 10 --kv bf16 > build\_ST_cp16ke.txt 2>&1
echo == cp23km smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp23km.txt --ctx 32768 --max-new 10 --kv bf16 > build\_ST_cp23km.txt 2>&1
echo == cp23ke smallt
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp23ke.txt --ctx 32768 --max-new 10 --kv bf16 > build\_ST_cp23ke.txt 2>&1
echo ALLDONE