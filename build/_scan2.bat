@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --max-new 8 --kv rk4v4-e8"
timeout /t 3 >nul
echo ===ctx86016===
%RUN% --ctx 86016
echo ===ctx90112===
%RUN% --ctx 90112
echo ===ctx94208===
%RUN% --ctx 94208
echo ===ctx98304===
%RUN% --ctx 98304
echo ===ctx98304_again===
%RUN% --ctx 98304
echo ALLDONE_SCAN2