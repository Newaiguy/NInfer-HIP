@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set NINFER_ATTN_XCHECK=1
echo == 16ke
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp16ke.txt --ctx 24576 --max-new 3 --kv bf16 --no-graph > build\_XC_16ke.txt 2>&1
echo == 16km
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp16km.txt --ctx 24576 --max-new 3 --kv bf16 --no-graph > build\_XC_16km.txt 2>&1
echo == 8km
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_cp8km.txt --ctx 16384 --max-new 3 --kv bf16 --no-graph > build\_XC_8km.txt 2>&1
echo ALLDONE