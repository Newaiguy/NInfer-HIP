@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
set EXE=D:\ninfer-hip-migrate\build\ninfer_mini_nordc.exe
set RUN=python probe_rebuilt\run_capture.py %EXE% %ART%
echo == 32k c1024
set NINFER_PREFILL_CHUNK=1024
%RUN% --tasks tasks_cp32km.txt --ctx 32768 --max-new 4 --kv rk4v4-e8 > build\_C_32_1024.txt 2>&1
echo == 32k c2048
set NINFER_PREFILL_CHUNK=2048
%RUN% --tasks tasks_cp32km.txt --ctx 32768 --max-new 4 --kv rk4v4-e8 > build\_C_32_2048.txt 2>&1
echo == 32k c4096
set NINFER_PREFILL_CHUNK=4096
%RUN% --tasks tasks_cp32km.txt --ctx 32768 --max-new 4 --kv rk4v4-e8 > build\_C_32_4096.txt 2>&1
echo == 96k c4096
%RUN% --tasks tasks_cp128km.txt --ctx 131072 --max-new 8 --kv rk4v4-e8 > build\_C_96_4096.txt 2>&1
set NINFER_PREFILL_CHUNK=
echo == true128k c1024
set NINFER_PREFILL_CHUNK=1024
%RUN% --tasks tasks_true128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_C_128_1024.txt 2>&1
echo == true128k c4096
set NINFER_PREFILL_CHUNK=4096
%RUN% --tasks tasks_true128k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 > build\_C_128_4096.txt 2>&1
echo ALLDONE