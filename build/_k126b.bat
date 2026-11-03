@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set C=--tasks tasks_128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8

echo ===S1 126K mtp2 batched=== > build\_k126.txt
%RUN% build\ninfer_mini_nordc.exe %ART% %C% --spec mtp --draft-tokens 2 >> build\_k126.txt 2>&1

echo ===S2 126K mtp2 pertoken=== >> build\_k126.txt
set NINFER_MT_BATCH=0
%RUN% build\ninfer_mini_nordc.exe %ART% %C% --spec mtp --draft-tokens 2 >> build\_k126.txt 2>&1
set NINFER_MT_BATCH=

echo ===S3 126K ar=== >> build\_k126.txt
%RUN% build\ninfer_mini_nordc.exe %ART% %C% >> build\_k126.txt 2>&1
echo DONE_K126
