@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo ===== CP32K bf16 SIMT
%RC% %EXE% %ART% --tasks tasks_cp32k.txt --ctx 36864 --max-new 12 --kv bf16 > build\_C32_simt.txt 2>&1
echo ===== CP32K bf16 WMMA
set NINFER_ATTN_SIMT=0
%RC% %EXE% %ART% --tasks tasks_cp32k.txt --ctx 36864 --max-new 12 --kv bf16 > build\_C32_wmma.txt 2>&1
echo ===== CP32K int4 WMMA
%RC% %EXE% %ART% --tasks tasks_cp32k.txt --ctx 36864 --max-new 12 --kv rk4v4-e8 > build\_C32_i4w.txt 2>&1
echo ALLDONE
set NINFER_ATTN_SIMT=