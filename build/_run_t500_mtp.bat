@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
echo === t500 AR ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 32 --kv rk4v4-e8 > build\_i4_t500_ar.txt 2>&1
echo === t500 MTP dw1 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_i4_t500_mtp1.txt 2>&1
echo === t500 MTP dw3 ===
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_t500.txt --ctx 4096 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 3 > build\_i4_t500_mtp3.txt 2>&1
echo ALLDONE
