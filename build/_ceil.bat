@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8 --tasks tasks_cp64km.txt"
echo ===ctx106496===
%RUN% --ctx 106496
echo ===ctx114688===
%RUN% --ctx 114688
echo ===ctx122880===
%RUN% --ctx 122880
echo ALLDONE_CEIL