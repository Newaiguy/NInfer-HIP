@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --tasks tasks_cp1km.txt --ctx 8192 --max-new 8 --kv bf16 > build\_G_1km_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp1ke.txt --ctx 8192 --max-new 8 --kv bf16 > build\_G_1ke_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp4km.txt --ctx 12288 --max-new 8 --kv bf16 > build\_G_4km_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 8 --kv bf16 > build\_G_4ke_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 8 --kv bf16 > build\_G_8km_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp8ke.txt --ctx 16384 --max-new 8 --kv bf16 > build\_G_8ke_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 8 --kv bf16 > build\_G_16km_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp16ke.txt --ctx 24576 --max-new 8 --kv bf16 > build\_G_16ke_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp23km.txt --ctx 32768 --max-new 8 --kv bf16 > build\_G_23km_w.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp23ke.txt --ctx 32768 --max-new 8 --kv bf16 > build\_G_23ke_w.txt 2>&1
set NINFER_ATTN_SIMT=
%RC% %EXE% %ART% --tasks tasks_cp23km.txt --ctx 32768 --max-new 8 --kv bf16 > build\_G_23km_s.txt 2>&1
%RC% %EXE% %ART% --tasks tasks_cp23ke.txt --ctx 32768 --max-new 8 --kv bf16 > build\_G_23ke_s.txt 2>&1
echo ALLDONE