@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===thermal discriminator=== > build\_th.txt
echo --- E: ctx49152 hot (3rd heavy run before) --- >> build\_th.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 >> build\_th.txt 2>&1
echo --- idle 120s --- >> build\_th.txt
ping -n 121 127.0.0.1 >nul
echo --- F: ctx49152 after 120s idle --- >> build\_th.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 >> build\_th.txt 2>&1
echo DONE_TH
