@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set RUN=python probe_rebuilt\run_capture.py
echo ===bracket sweep===> build\_cv2.txt
echo --- ctx90112 --- >> build\_cv2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 90112 --max-new 8 --kv rk4v4-e8 >> build\_cv2.txt 2>&1
echo --- ctx94208 --- >> build\_cv2.txt
%RUN% build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 94208 --max-new 8 --kv rk4v4-e8 >> build\_cv2.txt 2>&1
echo DONE_CV2