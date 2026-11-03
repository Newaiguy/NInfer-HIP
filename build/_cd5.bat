@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
set NINFER_KVCAP_DIAG=1
echo ===envelope vs pool (diag relaxed)===> build\_cd5.txt
echo --- F1: env131072 pool16384 frontier4K --- >> build\_cd5.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 131072 --kvcap 16384 --max-new 12 --kv rk4v4-e8 >> build\_cd5.txt 2>&1
echo --- F2: env49152 pool49152 frontier4K (control) --- >> build\_cd5.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_cd5.txt 2>&1
echo --- F4: env131072 pool65536 frontier48K --- >> build\_cd5.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --kvcap 65536 --max-new 8 --kv rk4v4-e8 >> build\_cd5.txt 2>&1
echo DONE_CD5
