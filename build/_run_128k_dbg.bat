@echo off
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
set NINFER_MTP_ATTN_WINDOW=0
cd /d D:\ninfer-hip-migrate
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_128k.txt --ctx 131072 --max-new 8 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_a128k_dbg.txt 2>&1
echo EXIT=%ERRORLEVEL%
