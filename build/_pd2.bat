@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===dec-prof max-new 70===> build\_pd2.txt
set NINFER_PROFILE_DECODE=1
echo --- pd2_ctx49152 --- >> build\_pd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 49152 --max-new 70 --kv rk4v4-e8 --no-graph >> build\_pd2.txt 2>&1
set NINFER_PROFILE_DECODE=
set NINFER_PROFILE_DECODE=1
echo --- pd2_ctx81920 --- >> build\_pd2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_t3k.txt --ctx 81920 --max-new 70 --kv rk4v4-e8 --no-graph >> build\_pd2.txt 2>&1
set NINFER_PROFILE_DECODE=
echo DONE_PD2