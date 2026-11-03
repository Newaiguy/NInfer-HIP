@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_fw96k.txt"
echo ===fw96k_ctx98304===
%RUN% --ctx 98304
echo ===fw96k_ctx100352===
%RUN% --ctx 100352
echo ALLDONE_96S