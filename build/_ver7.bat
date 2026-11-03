@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===A AR8K ===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8
echo ===B AR32K ===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8
echo ===C MTPdw2===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_t3kL.txt --ctx 8192 --max-new 64 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo ===D 126K===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_true128k.txt --ctx 131072 --max-new 16 --kv rk4v4-e8
echo VER7_DONE