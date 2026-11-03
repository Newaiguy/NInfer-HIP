@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_SPLIT_CTAS_PER_SM=8
echo === 48K ctas8 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp64km.txt --ctx 65536 --max-new 16 --kv rk4v4-e8 > build\_CT8_48.txt 2>&1
echo === 96K ctas8 ===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp128km.txt --ctx 131072 --max-new 16 --kv rk4v4-e8 > build\_CT8_96.txt 2>&1
echo ALLDONE