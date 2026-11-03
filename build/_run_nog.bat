@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 22K nog ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_22000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --no-graph > build\_g22_nog.txt 2>&1
echo === 24K nog ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --no-graph > build\_g24_nog.txt 2>&1
echo === 32K nog ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 8 --kv rk4v4-e8 --no-graph > build\_g32_nog.txt 2>&1
echo === 24K bf16 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv bf16 > build\_g24_bf16.txt 2>&1
echo ALLDONE