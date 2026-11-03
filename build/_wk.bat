@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
powershell -NoProfile -ExecutionPolicy Bypass -File D:\ninfer-hip-migrate\build\_wake.ps1
echo ===wake test===> build\_wk.txt
echo --- ctx81920 after wake --- >> build\_wk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_wk.txt 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -File D:\ninfer-hip-migrate\build\_wake.ps1
echo --- ctx81920 again after wake --- >> build\_wk.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_wk.txt 2>&1
echo DONE_WK