@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set A=E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 8 --kv bf16 > build\_b_ar_g.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 8 --kv bf16 --no-graph > build\_b_ar_ng.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 8 --kv bf16 --spec mtp --draft-tokens 1 > build\_b_mtp_g.txt 2>&1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe %A% --tasks tasks_short.txt --ctx 32768 --max-new 8 --kv bf16 --spec mtp --draft-tokens 1 --no-graph > build\_b_mtp_ng.txt 2>&1
echo DONE
