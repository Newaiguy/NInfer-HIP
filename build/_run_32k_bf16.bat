@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 > build\_32k_ar_bf16.txt 2>&1
echo DONE_AR
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 --spec mtp --draft-tokens 1 > build\_32k_mtp1_bf16.txt 2>&1
echo DONE_MTP1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 --spec mtp --draft-tokens 2 > build\_32k_mtp2_bf16.txt 2>&1
echo DONE_MTP2
