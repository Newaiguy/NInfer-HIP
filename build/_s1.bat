@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo ===== BF16 32K default(SIMT)
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 > build\_L_bf_simt.txt 2>&1
echo ===== BF16 32K SIMT=0(WMMA)
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 > build\_L_bf_wmma.txt 2>&1
echo ===== INT4 32K SIMT=0(WMMA)
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_L_i4_wmma.txt 2>&1
set NINFER_ATTN_SIMT=
echo ===== INT4 32K default(SIMT)
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 > build\_L_i4_simt.txt 2>&1
echo ALLDONE