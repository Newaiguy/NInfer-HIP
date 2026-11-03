@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_DEBUG=1
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_short.txt --ctx 32768 --max-new 4 --kv bf16 --no-graph --spec mtp --draft-tokens 3 > build\_dbg_nograph.txt 2>&1
echo DONE
