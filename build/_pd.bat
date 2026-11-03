@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===decode op profile, no-graph===> build\_pd.txt
set NINFER_PROFILE_DECODE=1
echo --- profile_t3k_ctx49152 --- >> build\_pd.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 --no-graph >> build\_pd.txt 2>&1
set NINFER_PROFILE_DECODE=
set NINFER_PROFILE_DECODE=1
echo --- profile_t3k_ctx81920 --- >> build\_pd.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 --no-graph >> build\_pd.txt 2>&1
set NINFER_PROFILE_DECODE=
echo DONE_PD