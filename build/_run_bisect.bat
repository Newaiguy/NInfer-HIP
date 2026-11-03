@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 20000 int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_20000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_n20_i4.txt 2>&1
echo === 24000 int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_n24_i4.txt 2>&1
echo === 28000 int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_28000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_n28_i4.txt 2>&1
echo ALLDONE