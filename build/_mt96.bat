@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RC=python probe_rebuilt\run_capture.py
echo == 96k mtp dw2
%RC% %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 2 > build\_MT_96kMTP2.txt 2>&1
echo == 96k mtp dw1
%RC% %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_MT_96kMTP1.txt 2>&1
echo ALLDONE