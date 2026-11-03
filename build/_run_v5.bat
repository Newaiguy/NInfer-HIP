@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === 32K AR ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 > build\_v5_32k_ar.txt 2>&1
echo === 32K MTP1 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_v5_32k_mtp1.txt 2>&1
echo === 12K MTP3 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_v5_12k_mtp3.txt 2>&1
echo === 12K dflash2 ===
python probe_rebuilt\run_capture.py build\engineA.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_12k.txt --ctx 20480 --max-new 24 --kv rk4v4-e8 --spec dflash2 --draft-tokens 5 > build\_v5_12k_df2.txt 2>&1
echo ALLDONE