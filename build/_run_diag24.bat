@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 24K acczero ===
set NINFER_ACC_ZERO=1
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_d24_acc0.txt 2>&1
set NINFER_ACC_ZERO=
echo === 24K splits16 ===
set NINFER_SIMT_SPLITS=16
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_d24_sp16.txt 2>&1
set NINFER_SIMT_SPLITS=
echo === 24K splits64 ===
set NINFER_SIMT_SPLITS=64
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_24000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_d24_sp64.txt 2>&1
set NINFER_SIMT_SPLITS=
echo === 22K ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_22000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_d22.txt 2>&1
echo === 21K ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_21000tok.txt --ctx 40960 --max-new 8 --kv rk4v4-e8 > build\_d21.txt 2>&1
echo ALLDONE