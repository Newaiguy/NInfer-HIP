@echo off
set PYTHONIOENCODING=utf-8
cd /d D:\ninfer-hip-migrate
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===L1 48K AR=== > build\_lc.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_cp64km.txt --ctx 49152 --max-new 16 --kv rk4v4-e8 >> build\_lc.txt 2>&1
echo ===L2 32K AR=== >> build\_lc.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv rk4v4-e8 >> build\_lc.txt 2>&1
echo ===L3 12K AR=== >> build\_lc.txt
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %ART% --tasks tasks_12k.txt --ctx 20480 --max-new 16 --kv rk4v4-e8 >> build\_lc.txt 2>&1
echo DONE_LC
