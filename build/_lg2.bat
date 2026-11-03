@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == c32a
%RC% %EXE% %ART% --tasks tasks_c32a.txt --ctx 40960 --max-new 10 --kv bf16 > build\_AL_c32a.txt 2>&1
echo == c32b
%RC% %EXE% %ART% --tasks tasks_c32b.txt --ctx 40960 --max-new 10 --kv bf16 > build\_AL_c32b.txt 2>&1
echo == c32a int4
%RC% %EXE% %ART% --tasks tasks_c32a.txt --ctx 40960 --max-new 10 --kv rk4v4-e8 > build\_AL_c32ai4.txt 2>&1
echo == c16c
%RC% %EXE% %ART% --tasks tasks_c16c.txt --ctx 24576 --max-new 10 --kv bf16 > build\_AL_c16c.txt 2>&1
echo == 32k long AR
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv bf16 > build\_MT_longAR.txt 2>&1
echo == 32k long MTP dw1
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv bf16 --spec mtp --draft-tokens 1 > build\_MT_longMTP1.txt 2>&1
echo == 32k long MTP dw2
%RC% %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 32 --kv bf16 --spec mtp --draft-tokens 2 > build\_MT_longMTP2.txt 2>&1
echo ALLDONE