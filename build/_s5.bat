@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == smallT 8km
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 8 --kv bf16 > build\_T_8km.txt 2>&1
echo == smallT 16km
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 8 --kv bf16 > build\_T_16km.txt 2>&1
set NINFER_DECODE_WMMA=
echo == simt splits=1 8km
set NINFER_SIMT_SPLITS=1
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 8 --kv bf16 > build\_T_8km_s1.txt 2>&1
echo == simt splits=8 8km
set NINFER_SIMT_SPLITS=8
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 8 --kv bf16 > build\_T_8km_s8.txt 2>&1
set NINFER_SIMT_SPLITS=
echo == smallT 4ke (control)
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 8 --kv bf16 > build\_T_4ke.txt 2>&1
set NINFER_DECODE_WMMA=
echo ALLDONE