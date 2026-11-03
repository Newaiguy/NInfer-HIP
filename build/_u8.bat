@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RC=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8
echo ===A 12k ar===
%RC% --tasks tasks_12k.txt --ctx 20480 --max-new 24
echo ===B 48k ar===
%RC% --tasks tasks_cp64km.txt --ctx 49152 --max-new 24
echo ===C 126k ar===
%RC% --tasks tasks_true128k.txt --ctx 131072 --max-new 16
echo ===D 12k dw2===
%RC% --tasks tasks_12k.txt --ctx 20480 --max-new 48 --spec mtp --draft-tokens 2
echo ALLDONE_U8
