@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===max-new artifact test (steady state vs short)===> build\_mn.txt
echo --- ctx81920 maxnew48 --- >> build\_mn.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 48 --kv rk4v4-e8 >> build\_mn.txt 2>&1
echo --- ctx98304 maxnew48 --- >> build\_mn.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 98304 --max-new 48 --kv rk4v4-e8 >> build\_mn.txt 2>&1
echo DONE_MN