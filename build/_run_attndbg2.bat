@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ORACLE_LOOP=8
set NINFER_MTP_COL_BACK=1
set NINFER_MTP_ATTN_DBG=1
set NINFER_MTP_DIRECT_ATTN=1
set NINFER_MTP_ORACLE_DIRECT=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 8192 --max-new 4 --kv rk4v4-e8 --no-graph --spec mtp --draft-tokens 4 > build\_attndbg2.txt 2>&1
echo DONE
