@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set SNAP=D:\ninfer-hip-migrate\releases\ninfer-hip-0.1.0-pre-r6
echo ===snap smoke 8k===
python probe_rebuilt\run_capture.py %SNAP%\bin\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks %SNAP%\tasks\tasks_cp8km.txt --ctx 16384 --max-new 16 --kv rk4v4-e8
echo ALLDONE_SNAP
