@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===dummy at ctx81920 (fast baseline)===> build\_dm.txt
echo --- ctx81920 dummy512 --- >> build\_dm.txt
set NINFER_DUMMY_MB=512
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_dm.txt 2>&1
echo --- ctx81920 dummy2048 --- >> build\_dm.txt
set NINFER_DUMMY_MB=2048
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_dm.txt 2>&1
set NINFER_DUMMY_MB=
echo DONE_DM