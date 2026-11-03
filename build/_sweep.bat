@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == ctas8 long32k bf16
set NINFER_SPLIT_CTAS_PER_SM=8
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv bf16 > build\_SP_c8.txt 2>&1
echo == ctas11 long32k bf16
set NINFER_SPLIT_CTAS_PER_SM=11
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv bf16 > build\_SP_c11.txt 2>&1
echo == ctas11 cp32km bf16
set NINFER_SPLIT_CTAS_PER_SM=11
%RC% %EXE% %ART% --tasks tasks_cp32km.txt --ctx 32768 --max-new 10 --kv bf16 > build\_SP_cp.txt 2>&1
echo == ctas11 96k int4
set NINFER_SPLIT_CTAS_PER_SM=11
%RC% %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_SP_96k.txt 2>&1
set NINFER_SPLIT_CTAS_PER_SM=
echo ALLDONE