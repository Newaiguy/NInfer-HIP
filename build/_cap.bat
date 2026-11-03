@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py

echo ===A 48K prompt ctx131072 AR new=== > build\_cap.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_cap.txt 2>&1

echo ===B 48K prompt ctx49152 AR new=== >> build\_cap.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 12 --kv rk4v4-e8 >> build\_cap.txt 2>&1

echo ===C 126K AR OLD exe=== >> build\_cap.txt
%RUN% build\enginePRE.exe %ART% --tasks tasks_128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8 >> build\_cap.txt 2>&1
echo DONE_CAP
