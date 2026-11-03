@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===true128k clean baseline===> build\_t128.txt
echo --- AR_128k --- >> build\_t128.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_t128.txt 2>&1
echo --- MTP2_128k --- >> build\_t128.txt
%RUN% build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 --spec mtp --draft-tokens 2 >> build\_t128.txt 2>&1
echo DONE_T128