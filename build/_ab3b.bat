@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EM=build\enginePRE.exe
set RUN=python probe_rebuilt\run_capture.py
set C48=--tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8

echo ===H0 health 12K ar=== > build\_ab3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 12 --kv rk4v4-e8 >> build\_ab3.txt 2>&1

echo ===A1 OLD ar 48k=== >> build\_ab3.txt
%RUN% %EM% %ART% %C48% >> build\_ab3.txt 2>&1

echo ===B1 NEW ar 48k=== >> build\_ab3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% %C48% >> build\_ab3.txt 2>&1

echo ===A2 OLD mtp2=== >> build\_ab3.txt
%RUN% %EM% %ART% %C48% --spec mtp --draft-tokens 2 >> build\_ab3.txt 2>&1

echo ===B2 NEW mtp2 batched=== >> build\_ab3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% %C48% --spec mtp --draft-tokens 2 >> build\_ab3.txt 2>&1

echo ===B3 NEW mtp2 pertoken=== >> build\_ab3.txt
set NINFER_MT_BATCH=0
%RUN% build\ninfer_mini_nordc.exe %ART% %C48% --spec mtp --draft-tokens 2 >> build\_ab3.txt 2>&1
set NINFER_MT_BATCH=

echo ===A3 OLD ar 48k again=== >> build\_ab3.txt
%RUN% %EM% %ART% %C48% >> build\_ab3.txt 2>&1

echo ===B4 NEW ar 48k again=== >> build\_ab3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% %C48% >> build\_ab3.txt 2>&1
echo DONE_AB3
