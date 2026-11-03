@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 24006 sp16 nog ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 --no-graph > build\_e24_sp16_nog.txt 2>&1
echo === 21226 sp16 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_21000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8  > build\_e21_sp16.txt 2>&1
echo === 20500 sp32 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_20500tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8  > build\_e205_sp32.txt 2>&1
echo === 21000 sp32 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_21000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8  > build\_e21_sp32.txt 2>&1
echo ALLDONE