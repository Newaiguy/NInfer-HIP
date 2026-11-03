@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set "RUN=python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --kv rk4v4-e8 --max-new 8"
echo ===D_48k_at_131072===
%RUN% --tasks tasks_cp64km.txt --ctx 131072
echo ===E_96k_at_131072===
%RUN% --tasks tasks_fw96k.txt --ctx 131072
echo ALLDONE_DISC