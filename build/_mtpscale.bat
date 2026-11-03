@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RC=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 64 --kv rk4v4-e8
echo ===AR 12k===
%RC%
echo ===dw1 12k===
%RC% --spec mtp --draft-tokens 1
echo ===dw2 12k===
%RC% --spec mtp --draft-tokens 2
echo ===dw3 12k===
%RC% --spec mtp --draft-tokens 3
echo ALLDONE_MS
