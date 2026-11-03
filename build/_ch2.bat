@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RUN=python probe_rebuilt\run_capture.py %EXE% %ART%
echo == true128k c1024
set NINFER_PREFILL_CHUNK=1024
%RUN% --tasks tasks_true128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_C_128_1024.txt 2>&1
echo == true128k c2048
set NINFER_PREFILL_CHUNK=2048
%RUN% --tasks tasks_true128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_C_128_2048.txt 2>&1
echo ALLDONE