@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set A=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_t500.txt --ctx 32768 --max-new 4 --kv bf16 > build\_f1_t500.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph > build\_f1_ar.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 24 --kv bf16 --no-graph --spec mtp --draft-tokens 1 > build\_f1_mtp.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 > build\_f1_32k_ar.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_long.txt --ctx 32768 --max-new 16 --kv bf16 --spec mtp --draft-tokens 1 > build\_f1_32k_mtp.txt 2>&1
echo DONE
