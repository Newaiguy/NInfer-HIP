@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
copy /y build\infer_mini_nordc.exe build\golden1.exe > nul
echo ===G1 8K===
python probe_rebuilt\run_capture.py build\golden1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_cp8km.txt --ctx 16384 --max-new 12 --kv rk4v4-e8
echo ===G1 32K===
python probe_rebuilt\run_capture.py build\golden1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 12 --kv rk4v4-e8
echo ===G1 126K===
python probe_rebuilt\run_capture.py build\golden1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_true128k.txt --ctx 131072 --max-new 12 --kv rk4v4-e8
echo ===G1 MTP 8K===
python probe_rebuilt\run_capture.py build\golden1.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t3kL.txt --ctx 8192 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 2
echo DONE_G1B