@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===bw-instrumented sweep===> build\_bw.txt
echo --- ctx49152 --- >> build\_bw.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 8 --kv rk4v4-e8 >> build\_bw.txt 2>&1
echo --- ctx81920 --- >> build\_bw.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_bw.txt 2>&1
echo --- ctx131072 --- >> build\_bw.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 131072 --max-new 8 --kv rk4v4-e8 >> build\_bw.txt 2>&1
echo DONE_BW