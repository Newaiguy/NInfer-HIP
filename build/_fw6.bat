@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set EXE=build\infer_mini_nordc.exe
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===FW64K===
python probe_rebuilt\run_capture.py %EXE% %ART% --tasks tasks_fw64k.txt --ctx 65536 --max-new 12 --kv rk4v4-e8
echo FW6DONE