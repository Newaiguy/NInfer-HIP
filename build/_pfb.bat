@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_PROFILE_PREFILL=1
set ART=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
echo ===PF32K-BF16===
python probe_rebuilt\run_capture.py build\infer_mini_nordc.exe %ART% --tasks tasks_long.txt --ctx 32768 --max-new 2 --kv bf16
echo ALLDONE_PFB