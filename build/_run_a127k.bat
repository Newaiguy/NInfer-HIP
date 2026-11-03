@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii127k.txt --ctx 131072 --max-new 10 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_a127k_dw1.txt 2>&1
echo DONE
