@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii200k.txt --ctx 131072 --max-new 24 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_a100k_bigctx.txt 2>&1
echo DONE
