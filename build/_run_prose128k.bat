@echo off
set PYTHONIOENCODING=utf-8
set NINFER_MTP_ATTN_WINDOW=0
cd /d D:\ninfer-hip-migrate
echo ==== AR ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose128k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 > build\_p128k_ar.txt 2>&1
echo ==== DW1 ====
python probe_rebuilt\run_capture.py build\ninfer_mini_nordc.exe E:\ninfer-models\Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --tasks tasks_prose128k.txt --ctx 131072 --max-new 32 --kv rk4v4-e8 --spec mtp --draft-tokens 1 > build\_p128k_dw1.txt 2>&1
echo DONE
