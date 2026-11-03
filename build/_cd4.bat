@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===pool span vs commit pressure===> build\_cd4.txt
echo --- D: ctx49152 kvcap131072 (pool 2.35G, env 49152) --- >> build\_cd4.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --kvcap 131072 --max-new 8 --kv rk4v4-e8 >> build\_cd4.txt 2>&1
echo --- E: ctx49152 kvcap49152 + dummy1024MB --- >> build\_cd4.txt
set NINFER_DUMMY_MB=1024
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 >> build\_cd4.txt 2>&1
echo DONE_CD4
