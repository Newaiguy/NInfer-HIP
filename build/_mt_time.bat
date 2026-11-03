@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTTIME=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RC=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --no-graph
echo ===dw1===
%RC% --spec mtp --draft-tokens 1
echo ===dw2===
%RC% --spec mtp --draft-tokens 2
echo ===dw3===
%RC% --spec mtp --draft-tokens 3
echo ALLDONE_MTTIME
