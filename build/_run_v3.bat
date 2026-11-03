@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === quick AR ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 8 --kv rk4v4-e8 > build\_v3_quick.txt 2>&1
echo === zh ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_zh_small.txt --ctx 2048 --max-new 48 --kv rk4v4-e8 > build\_v3_zh.txt 2>&1
echo === 12K AR ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 48 --kv rk4v4-e8 > build\_v3_12k_ar.txt 2>&1
echo === 12K MTP dw1 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_v3_12k_mtp1.txt 2>&1
echo === 12K MTP dw3 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_v3_12k_mtp3.txt 2>&1
echo === 32K AR ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 > build\_v3_32k_ar.txt 2>&1
echo === 32K MTP dw1 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_v3_32k_mtp1.txt 2>&1
echo ALLDONE