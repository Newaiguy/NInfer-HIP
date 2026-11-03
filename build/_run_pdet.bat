@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set NINFER_DEBUG_LAYERS=1
set NINFER_DUMP_MIN_T=1024
set NINFER_DUMP_MAX=1000
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 2 --kv int8 > build\_PA.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_14000tok.txt --ctx 40960 --max-new 2 --kv int8 > build\_PB.txt 2>&1
echo ALLDONE