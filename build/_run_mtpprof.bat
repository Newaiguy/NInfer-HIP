@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=2048
set NINFER_PROFILE_DECODE=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii32k.txt --ctx 40000 --max-new 48 --kv rk4v4-e8 --spec mtp --draft-tokens 1 --no-graph > build\_mtpprof.txt 2>&1
echo DONE
