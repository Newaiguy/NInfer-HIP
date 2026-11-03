@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == A base 4ke
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_W_4ke_base.txt 2>&1
echo == B decwmma0 4ke
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp4ke.txt --ctx 12288 --max-new 10 --kv bf16 > build\_W_4ke_w0.txt 2>&1
set NINFER_DECODE_WMMA=
echo == C base 8km
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_W_8km_base.txt 2>&1
echo == D decwmma0 8km
set NINFER_DECODE_WMMA=0
%RC% %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 10 --kv bf16 > build\_W_8km_w0.txt 2>&1
set NINFER_DECODE_WMMA=
echo ALLDONE