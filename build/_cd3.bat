@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===envelope vs pool size (48K frontier)===> build\_cd3.txt
echo --- A: ctx131072 kvcap49152 --- >> build\_cd3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --kvcap 49152 --max-new 8 --kv rk4v4-e8 >> build\_cd3.txt 2>&1
echo --- B: ctx98304 kvcap65536 --- >> build\_cd3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 98304 --kvcap 65536 --max-new 8 --kv rk4v4-e8 >> build\_cd3.txt 2>&1
echo --- C: ctx98304 kvcap98304 (control) --- >> build\_cd3.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 98304 --kvcap 98304 --max-new 8 --kv rk4v4-e8 >> build\_cd3.txt 2>&1
echo DONE_CD3
