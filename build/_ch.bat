@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\infer_mini_nordc.exe
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===CH-32K-1024===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===CH-32K-2048===
set NINFER_PREFILL_CHUNK=2048
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===CH-32K-4096===
set NINFER_PREFILL_CHUNK=4096
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv rk4v4-e8
echo ===CH-65K-1024===
set NINFER_PREFILL_CHUNK=
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 2 --kv rk4v4-e8
echo ===CH-65K-2048===
set NINFER_PREFILL_CHUNK=2048
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 2 --kv rk4v4-e8
echo CHDONE