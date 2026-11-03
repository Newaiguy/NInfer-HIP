@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == 16km ctx16384
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_N_16km_c16.txt 2>&1
echo == 16km splits64
set NINFER_SIMT_SPLITS=64
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_N_16km_s64.txt 2>&1
set NINFER_SIMT_SPLITS=
echo == 16km splits128
set NINFER_SIMT_SPLITS=128
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_N_16km_s128.txt 2>&1
set NINFER_SIMT_SPLITS=
echo == 16km int4
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv rk4v4-e8 > build\_N_16km_i4.txt 2>&1
echo == 23km bf16
%RC% %EXE% %ART% --tasks tasks_cp23km.txt --ctx 32768 --max-new 10 --kv bf16 > build\_N_23km.txt 2>&1
echo ALLDONE