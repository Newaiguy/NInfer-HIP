@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===decode curve, fixed 48K frontier, varying ctx===> build\_cv.txt
echo --- ctx57344 --- >> build\_cv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 57344 --max-new 8 --kv rk4v4-e8 >> build\_cv.txt 2>&1
echo --- ctx65536 --- >> build\_cv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 8 --kv rk4v4-e8 >> build\_cv.txt 2>&1
echo --- ctx81920 --- >> build\_cv.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 81920 --max-new 8 --kv rk4v4-e8 >> build\_cv.txt 2>&1
echo DONE_CV
