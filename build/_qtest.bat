@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == 16ke
%RC% %EXE% %ART% --tasks tasks_cp16ke.txt --ctx 24576 --max-new 10 --kv bf16 > build\_Q_16ke.txt 2>&1
echo == 23ke
%RC% %EXE% %ART% --tasks tasks_cp23ke.txt --ctx 32768 --max-new 10 --kv bf16 > build\_Q_23ke.txt 2>&1
echo == 8ke
%RC% %EXE% %ART% --tasks tasks_cp8ke.txt --ctx 16384 --max-new 10 --kv bf16 > build\_Q_8ke.txt 2>&1
echo ALLDONE