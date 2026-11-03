@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set A=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_t500.txt --ctx 32768 --max-new 4 --kv bf16 > build\_r4_t500.txt 2>&1
set NINFER_PROFILE_VERIFY=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_r4_mtp.txt 2>&1
set NINFER_PROFILE_VERIFY=
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph > build\_r4_ar.txt 2>&1
echo DONE
