@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === pdbg A ===
cmd /c build\_run_pdbg3.bat
echo === pdbg B ===
cmd /c build\_run_pdbg3.bat
echo === quick int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 16 --kv rk4v4-e8 > build\_v4_q_i4.txt 2>&1
echo === zh int4 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_zh_small.txt --ctx 2048 --max-new 48 --kv rk4v4-e8 > build\_v4_zh.txt 2>&1
echo === 12K AR ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv rk4v4-e8 > build\_v4_12k_ar.txt 2>&1
echo === 12K MTP1 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_v4_12k_mtp1.txt 2>&1
echo ALLDONE