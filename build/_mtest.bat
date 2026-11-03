@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == cp4ke bf16 simt
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_M_4ke.txt 2>&1
echo == cp8km bf16 simt
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_M_8km.txt 2>&1
echo == cp16km bf16 simt
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 10 --kv bf16 > build\_M_16km.txt 2>&1
echo == cp8km int4 simt
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv rk4v4-e8 > build\_M_8km_i4.txt 2>&1
echo == zh small sanity
%RC% %EXE% %ART% --tasks tasks_zh_small.txt --ctx 2048 --max-new 48 --kv bf16 > build\_M_zh.txt 2>&1
echo ALLDONE