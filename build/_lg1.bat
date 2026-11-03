@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == cp32km bf16
%RC% %EXE% %ART% --tasks tasks_cp32km.txt --ctx 40960 --max-new 10 --kv bf16 > build\_LG_32kmbf.txt 2>&1
echo == cp64km int4
%RC% %EXE% %ART% --tasks tasks_cp64km.txt --ctx 73728 --max-new 10 --kv rk4v4-e8 > build\_LG_64kmi4.txt 2>&1
echo == cp128km int4
%RC% %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 10 --kv rk4v4-e8 > build\_LG_128kmi4.txt 2>&1
echo == ar12k
%RC% %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 > build\_RM_ar12k.txt 2>&1
echo == mtp12k dw2
%RC% %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 --spec mtp --draft-tokens 2 > build\_RM_mtp12kdw2.txt 2>&1
echo == mtp12k dw3
%RC% %EXE% %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv bf16 --spec mtp --draft-tokens 3 > build\_RM_mtp12kdw3.txt 2>&1
echo ALLDONE