@echo off
cd /d D:\ninfer-hip-migrate
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=2048
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w12_win2048.txt 2>&1
echo === win 512 ===
set NINFER_MTP_ATTN_WINDOW=512
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_ascii.txt --ctx 16384 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_w12_win512.txt 2>&1
echo DONE
