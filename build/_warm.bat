@echo off
cd /d D:\ninfer-hip-migrate
set "PYTHONIOENCODING=utf-8"
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===T126K_ALLOCBW1===
set "NINFER_ALLOC_BW=1"
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 20 --kv rk4v4-e8
set "NINFER_ALLOC_BW="
echo ===T126K_OLDBUILD===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_true128kL.txt --ctx 131072 --max-new 20 --kv rk4v4-e8
echo ALLDONE_WARM