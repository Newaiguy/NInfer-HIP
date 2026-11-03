@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose30k.txt --ctx 40960 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 2 --no-graph > build\_dbg30k_dw2.txt 2>&1
echo DONE
