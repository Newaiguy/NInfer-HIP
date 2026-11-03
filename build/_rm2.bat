@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == cp1km
%RC% %EXE% %ART% --tasks tasks_cp1km.txt --ctx 4096 --max-new 10 --kv bf16 > build\_RM_cp1km.txt 2>&1
echo == cp1ke
%RC% %EXE% %ART% --tasks tasks_cp1ke.txt --ctx 4096 --max-new 10 --kv bf16 > build\_RM_cp1ke.txt 2>&1
echo == cp32k bf16
%RC% %EXE% %ART% --tasks tasks_cp32k.txt --ctx 40960 --max-new 10 --kv bf16 > build\_RM_cp32kbf.txt 2>&1
echo == cp32k int4
%RC% %EXE% %ART% --tasks tasks_cp32k.txt --ctx 40960 --max-new 10 --kv rk4v4-e8 > build\_RM_cp32ki4.txt 2>&1
echo == 12k mtp dw1
%RC% %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 --spec mtp --draft-tokens 1 > build\_RM_mtp12k.txt 2>&1
echo == 12k ar
%RC% %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 > build\_RM_ar12k.txt 2>&1
echo ALLDONE