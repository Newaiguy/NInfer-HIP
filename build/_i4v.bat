@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == cp8km int4
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 8192 --max-new 10 --kv rk4v4-e8 > build\_V_cp8.txt 2>&1
echo == cp8km bf16
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 8192 --max-new 10 --kv bf16 > build\_V_cp8b.txt 2>&1
echo == cp32km int4
%RC% %EXE% %ART% --tasks tasks_cp32km.txt --ctx 32768 --max-new 10 --kv rk4v4-e8 > build\_V_cp32.txt 2>&1
echo == long32k int4
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 > build\_V_long32.txt 2>&1
echo ALLDONE